"""Voyage contextualized document limits and rejected backfill recovery."""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from collections import Counter
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_lcm import chunking, command, embedding_provider
from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import (
    ChunkDispatchCallbacks,
    HttpResponse,
    ProviderCircuitOpen,
    ProviderPreDispatchError,
    VoyageChunkRejectionBudgetExhausted,
    VoyageError,
    VoyageProvider,
)
from hermes_lcm.vector_store import VectorStore
from tests.test_chunk_backfill import _seed_messages

_MODEL = "voyage-context-3"
_APPLY = "embed backfill --corpus chunks --apply --confirm-raw-text --limit 2000"


@pytest.fixture(autouse=True)
def synthetic_token_counts(monkeypatch):
    # One ASCII character is one synthetic token, in both chunking and Voyage.
    for module in (chunking, command, embedding_provider):
        monkeypatch.setattr(module, "count_tokens", len)
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")


def _long_chunks():
    # Every sentence exceeds the chunking target, so each becomes its own chunk.
    return [f"Part {i:03d} ".ljust(742 if i else 695, "x") + ".\n" for i in range(107)]


def _indexed(documents):
    pairs = iter(enumerate(text for document in documents for text in document))
    return [[next(pairs) for _ in document] for document in documents]


# The whole operation gets 3 seconds by default; a slow CI machine needs longer for 1,000 chunks.
_OWN_TIME = 120.0


class _VoyageTransport:
    def __init__(self, texts, *, reject=lambda _inputs: False):
        self.vectors = {text: (float(i + 1), 1.0) for i, text in enumerate(texts)}
        self.reject = reject
        self.calls = []
        self.rejections = []

    def __call__(self, *, payload, **_kwargs):
        inputs = payload["inputs"]
        self.calls.append(inputs)
        token_counts = [sum(map(embedding_provider.count_tokens, doc)) for doc in inputs]
        if (
            len(inputs) > 1_000
            or sum(token_counts) > 120_000
            or sum(map(len, inputs)) > 16_000
            or max(token_counts) > 32_000
            or self.reject(inputs)
        ):
            self.rejections.append(inputs)
            return HttpResponse(400, {}, b'{"detail":"document rejected"}')
        data = [
            {
                "index": document_index,
                "data": [
                    {"index": chunk_index, "embedding": self.vectors[text]}
                    for chunk_index, text in enumerate(doc)
                ],
            }
            for document_index, doc in enumerate(inputs)
        ]
        return HttpResponse(200, {}, json.dumps({"data": data}).encode())


def _contains_poison(inputs):
    return any("poison" in doc for doc in inputs)


def test_planner_splits_only_the_long_document():
    long_counts = list(map(len, _long_chunks()))
    assert len(long_counts) == 107 and sum(long_counts) == 79_561
    counts = [long_counts, [700] * 40, [700] * 40]
    plan = embedding_provider._plan_contextualized_requests(
        counts,
        doc_token_budget=embedding_provider._VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET,
        request_token_budget=embedding_provider._VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET,
        request_chunk_budget=embedding_provider._VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS,
        max_inputs=embedding_provider._VOYAGE_MAX_BATCH_ITEMS,
    )
    assert len(plan) > 1
    subdocs = [doc for request in plan for doc in request]
    assert [pair for doc in subdocs for pair in doc] == [
        (d, c) for d, document in enumerate(counts) for c in range(len(document))
    ]
    assert subdocs[-2:] == [[(d, c) for c in range(40)] for d in (1, 2)]
    for request in plan:
        assert len(request) <= 1_000
        assert sum(map(len, request)) <= 16_000
        tokens = [sum(counts[d][c] for d, c in doc) for doc in request]
        assert max(tokens) <= 28_800
        assert sum(tokens) <= 108_000


def test_provider_respects_document_cap_without_rejection():
    documents = [_long_chunks(), *[[f"Short message {i}"] for i in range(50)]]
    texts = [text for doc in documents for text in doc]
    transport = _VoyageTransport(texts)
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)

    batches = list(provider.embed_chunk_group_batches(_indexed(documents)))

    assert not transport.rejections
    assert [(i, v) for batch in batches for i, v in zip(batch.indexes, batch.vectors)] == [
        (i, transport.vectors[text]) for i, text in enumerate(texts)
    ]


def test_provider_splits_400_and_surfaces_the_terminal_rejection():
    documents = [["a", "poison", "b"], ["c"], ["d", "e"]]
    texts = [text for doc in documents for text in doc]
    transport = _VoyageTransport(texts, reject=_contains_poison)
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    provider.breaker.record_failure()
    dispatched = []
    accepted = []

    with pytest.raises(VoyageError, match=r"Voyage embedding request failed \(400\)") as error:
        for batch in provider.embed_chunk_group_batches(
            _indexed(documents), before_dispatch=dispatched.append,
        ):
            accepted.extend(zip(batch.indexes, batch.vectors))

    assert (error.value.kind, error.value.status_code) == ("bad_request", 400)
    assert transport.calls[0] == documents
    assert transport.calls.count([["poison"]]) == 1
    assert dispatched == [
        tuple(texts.index(text) for doc in inputs for text in doc) for inputs in transport.calls
    ]
    assert accepted == [
        (i, transport.vectors[text]) for i, text in enumerate(texts) if text != "poison"
    ]
    assert len(transport.calls) == 7
    assert len(transport.rejections) == 4
    assert provider.breaker._failures == 0


def test_split_rejection_preserves_existing_breaker_failure():
    statuses = iter((500, 400))
    dispatched = []

    def reject(**_kwargs):
        return HttpResponse(next(statuses), {}, b'{"detail":"provider error"}')

    provider = VoyageProvider(_MODEL, transport=reject)
    documents = _indexed([["a", "b"]])
    with pytest.raises(VoyageError) as error:
        list(provider.embed_chunk_group_batches(documents, before_dispatch=dispatched.append))
    assert (error.value.kind, error.value.status_code) == ("server_error", 500)
    assert provider.breaker._failures == 1

    def stop_after_rejection(exc, will_retry):
        assert (exc.kind, exc.status_code) == ("bad_request", 400)
        assert will_retry
        assert provider.breaker._failures == 1
        raise InterruptedError("stop before dispatching either half")

    hooks = ChunkDispatchCallbacks(dispatched.append, stop_after_rejection)
    with pytest.raises(InterruptedError, match="stop before dispatching either half"):
        list(provider.embed_chunk_group_batches(documents, before_dispatch=hooks))
    assert dispatched == [(0, 1), (0, 1)]
    assert provider.breaker._failures == 1


@pytest.mark.parametrize(
    "chunk_count, bad_indexes, expected_rejections",
    [
        pytest.param(32, (0,), 6, id="32-first"),
        pytest.param(32, (16,), 6, id="32-middle"),
        pytest.param(32, (31,), 6, id="32-last"),
        pytest.param(32, (0, 31), 11, id="32-two"),
        pytest.param(32, (0, 16, 31), 15, id="32-three"),
        pytest.param(1000, (0,), 10, id="1000-first"),
        pytest.param(1000, (500,), 10, id="1000-middle"),
        pytest.param(1000, (999,), 11, id="1000-last"),
        pytest.param(1000, (0, 999), 20, id="1000-two"),
        pytest.param(1000, (0, 500, 999), 28, id="1000-three"),
    ],
)
def test_provider_isolates_bad_chunks_within_rejection_budget(
    monkeypatch, chunk_count, bad_indexes, expected_rejections,
):
    texts = [f"chunk {index}" for index in range(chunk_count)]
    documents = [[text] for text in texts]
    bad_texts = {texts[index] for index in bad_indexes}
    transport = _VoyageTransport(
        texts, reject=lambda inputs: any(not bad_texts.isdisjoint(doc) for doc in inputs),
    )
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)
    accepted = []

    with pytest.raises(VoyageError) as error:
        for batch in provider.embed_chunk_group_batches(_indexed(documents)):
            accepted.extend(zip(batch.indexes, batch.vectors))

    assert (error.value.kind, error.value.status_code) == ("bad_request", 400)
    assert transport.calls[0] == documents
    assert accepted == [
        (i, transport.vectors[text]) for i, text in enumerate(texts) if text not in bad_texts
    ]
    assert all(transport.rejections.count([[text]]) == 1 for text in bad_texts)
    path_bound = math.ceil(math.log2(chunk_count)) + 1
    assert len(transport.rejections) == expected_rejections
    assert len(transport.rejections) <= path_bound * (1 if len(bad_indexes) == 1 else 4)
    assert len(transport.calls) == 2 * (expected_rejections - len(bad_indexes)) + 1
    record_failure.assert_not_called()
    assert provider.breaker._failures == 0


@pytest.mark.parametrize("chunk_count", [32, 1000])
def test_provider_caps_persistent_400s_and_records_one_breaker_failure(monkeypatch, chunk_count):
    texts = [f"chunk {index}" for index in range(chunk_count)]
    transport = _VoyageTransport(texts, reject=lambda _inputs: True)
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)
    accepted = []

    with pytest.raises(VoyageError) as error:
        for batch in provider.embed_chunk_group_batches(_indexed([texts])):
            accepted.append(batch)

    assert (error.value.kind, error.value.status_code) == ("bad_request", 400)
    assert accepted == []
    assert transport.calls[0] == [texts]
    assert len(transport.calls) == len(transport.rejections) == 4 * (math.ceil(math.log2(chunk_count)) + 1)
    record_failure.assert_called_once_with()
    assert provider.breaker._failures == 1


@pytest.mark.parametrize("with_callbacks", [False, True], ids=["no-hook", "hook"])
@pytest.mark.parametrize("grouped", [False, True], ids=["many-documents", "one-document"])
@pytest.mark.parametrize("chunk_count", range(1, 41))
def test_provider_counts_each_fully_rejected_request_once(
    monkeypatch, chunk_count, grouped, with_callbacks,
):
    texts = [f"chunk {index}" for index in range(chunk_count)]
    documents = _indexed([texts] if grouped else [[text] for text in texts])
    transport = _VoyageTransport(texts, reject=lambda _inputs: True)
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)
    callbacks = ChunkDispatchCallbacks(Mock(), Mock()) if with_callbacks else None
    budget = 4 * (math.ceil(math.log2(chunk_count)) + 1)
    requests = min(2 * chunk_count - 1, budget)
    budget_spent = requests == budget

    for failure_count in (1, 2):
        batches = provider.embed_chunk_group_batches(documents, before_dispatch=callbacks)
        if with_callbacks and chunk_count > 1 and not budget_spent:
            assert list(batches) == []
        else:
            with pytest.raises(VoyageError) as error:
                list(batches)
            assert type(error.value) is (
                VoyageChunkRejectionBudgetExhausted if budget_spent else VoyageError
            )
            assert (error.value.kind, error.value.status_code) == ("bad_request", 400)
        assert len(transport.calls) == len(transport.rejections) == failure_count * requests
        assert provider.breaker._failures == record_failure.call_count == failure_count
        assert provider.breaker.is_open() is (failure_count == 2)

    with pytest.raises(ProviderCircuitOpen):
        list(provider.embed_chunk_group_batches(documents, before_dispatch=callbacks))
    assert len(transport.calls) == 2 * requests
    assert provider.breaker._failures == record_failure.call_count == 2


@pytest.mark.parametrize("position", ["first", "middle", "last"])
@pytest.mark.parametrize("chunk_count", range(2, 11))
def test_one_bad_chunk_does_not_count_as_a_breaker_failure(monkeypatch, chunk_count, position):
    texts = [f"chunk {index}" for index in range(chunk_count)]
    bad_index = {"first": 0, "middle": chunk_count // 2, "last": chunk_count - 1}[position]
    texts[bad_index] = "poison"
    transport = _VoyageTransport(texts, reject=_contains_poison)
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    provider.breaker.record_failure()
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)

    accepted = []
    with pytest.raises(VoyageError) as error:
        for batch in provider.embed_chunk_group_batches(_indexed([texts])):
            accepted.extend(batch.indexes)
    assert (error.value.kind, error.value.status_code) == ("bad_request", 400)
    assert accepted == [index for index in range(chunk_count) if index != bad_index]
    assert provider.breaker._failures == 0
    record_failure.assert_not_called()


def test_spending_budget_after_acceptance_does_not_count_as_a_breaker_failure(monkeypatch):
    texts = [f"chunk {index}" for index in range(32)]
    rejected = set(texts[16:])
    transport = _VoyageTransport(
        texts, reject=lambda inputs: any(not rejected.isdisjoint(group) for group in inputs),
    )
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    provider.breaker.record_failure()
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)

    batches = provider.embed_chunk_group_batches(_indexed([texts]))
    assert next(batches).indexes == tuple(range(16))
    with pytest.raises(VoyageChunkRejectionBudgetExhausted):
        next(batches)
    assert len(transport.calls) == 25
    assert len(transport.rejections) == 24
    assert provider.breaker._failures == 0
    record_failure.assert_not_called()


@pytest.mark.parametrize("early_exit", ["hook", "deadline"])
def test_interrupted_rejection_tree_does_not_count_as_a_breaker_failure(monkeypatch, early_exit):
    now = 0.0
    monkeypatch.setattr(embedding_provider, "time", SimpleNamespace(monotonic=lambda: now))
    texts = ["a", "b"]
    transport = _VoyageTransport(texts, reject=lambda inputs: sum(map(len, inputs)) == 2)
    provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
    provider.breaker.record_failure()
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)

    def before_dispatch(indexes):
        pass

    def after_rejection(exc, will_retry):
        nonlocal now
        assert (exc.kind, exc.status_code) == ("bad_request", 400)
        assert will_retry
        if early_exit == "hook":
            raise InterruptedError("rejection hook stopped")
        if early_exit == "deadline":
            now = provider.timeout

    callbacks = ChunkDispatchCallbacks(before_dispatch, after_rejection)
    expected_error = {
        "hook": InterruptedError,
        "deadline": VoyageError,
    }[early_exit]
    expected_message = "rejection hook stopped" if early_exit == "hook" else "deadline exceeded"
    with pytest.raises(expected_error, match=expected_message):
        list(provider.embed_chunk_group_batches(_indexed([texts]), before_dispatch=callbacks))
    assert len(transport.calls) == 1
    assert len(transport.rejections) == 1
    assert provider.breaker._failures == 1
    record_failure.assert_not_called()


@pytest.mark.parametrize(
    ("phase", "expected_error", "transport_calls"),
    [
        ("pre-dispatch-deadline", ProviderPreDispatchError, 1),
        ("response-deadline", VoyageError, 2),
    ],
)
def test_deadline_inside_send_counts_as_a_breaker_failure_as_on_base(
    monkeypatch, phase, expected_error, transport_calls,
):
    now = 0.0
    monkeypatch.setattr(embedding_provider, "time", SimpleNamespace(monotonic=lambda: now))
    texts = ["a", "b"]
    transport = _VoyageTransport(texts, reject=lambda inputs: sum(map(len, inputs)) == 2)

    def send(**kwargs):
        nonlocal now
        response = transport(**kwargs)
        if phase == "response-deadline" and response.status == 200:
            now = provider.timeout
        return response

    provider = VoyageProvider(_MODEL, transport=send)
    provider.breaker.record_failure()
    record_failure = Mock(wraps=provider.breaker.record_failure)
    monkeypatch.setattr(provider.breaker, "record_failure", record_failure)

    def before_dispatch(indexes):
        nonlocal now
        if phase == "pre-dispatch-deadline" and len(indexes) == 1:
            now = provider.timeout

    def after_rejection(exc, will_retry):
        assert (exc.kind, exc.status_code) == ("bad_request", 400)
        assert will_retry

    callbacks = ChunkDispatchCallbacks(before_dispatch, after_rejection)
    with pytest.raises(expected_error, match="deadline exceeded") as error:
        list(provider.embed_chunk_group_batches(_indexed([texts]), before_dispatch=callbacks))
    if isinstance(error.value, VoyageError):
        assert error.value.kind == "timeout"
    assert len(transport.calls) == transport_calls
    assert len(transport.rejections) == 1
    assert provider.breaker._failures == 2
    record_failure.assert_called_once_with()
    assert provider.breaker.is_open()


def _runner(
    tmp_path, monkeypatch, messages, *, reject=lambda _inputs: False, use_real_resolver=False,
):
    db_path = tmp_path / "backfill.db"
    config = LCMConfig(
        database_path=str(db_path), embeddings_enabled=True,
        embedding_provider="voyage", embedding_model=_MODEL,
    )
    engine = SimpleNamespace(_config=config, _store=SimpleNamespace(db_path=db_path))
    _seed_messages(
        engine,
        [(i, "test-session", "history", "user", text, float(i))
         for i, text in enumerate(messages, 1)],
        register=False,
    )
    with closing(VectorStore(db_path, config=config)) as store:
        store.register_profile(_MODEL, "voyage", 2, revision="privacy:off", task="chunk")
    chunks = {
        chunk.chunk_id: chunk.text
        for i, text in enumerate(messages, 1)
        for chunk in chunking.chunk_message(i, "user", text)
    }
    transport = _VoyageTransport(chunks.values(), reject=reject)
    if use_real_resolver:
        monkeypatch.setattr(embedding_provider, "_default_http_transport", transport)
    else:
        provider = VoyageProvider(_MODEL, transport=transport, timeout=_OWN_TIME)
        monkeypatch.setattr(command, "resolve_provider", lambda *_args, **_kwargs: provider)
    return engine, chunks, transport


def _run_backfill(engine):
    report = command.handle_lcm_command(_APPLY, engine)
    fields = dict(line.split(": ", 1) for line in report.splitlines() if ": " in line)
    assert fields.get("status") in {"complete", "partial", "failed"}, report
    return report, fields


def _stored_vectors(engine):
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        rows = store._conn.execute("SELECT chunk_id, vec FROM lcm_chunk_vectors").fetchall()
    assert len(rows) == len({row[0] for row in rows})
    return {chunk_id: struct.unpack("<2f", vec) for chunk_id, vec in rows}


def _assert_stored_vectors(engine, chunks, transport):
    expected = {}
    for chunk_id, text in chunks.items():
        vector = transport.vectors[text]
        expected[chunk_id] = pytest.approx(tuple(value / math.hypot(*vector) for value in vector))
    assert _stored_vectors(engine) == expected


def _inflight(conn):
    return {
        embedded_id: (state, request_id)
        for embedded_id, state, request_id in conn.execute(
            "SELECT embedded_id, state, request_id FROM lcm_embedding_backfill_inflight"
        )
    }


def test_manual_backfill_embeds_the_measured_large_batch(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", "1000")
    long_chunks = _long_chunks()
    messages = ["".join(long_chunks), *[f"Short message {i}" for i in range(1894)]]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, messages)
    assert list(chunks.values())[:107] == long_chunks
    assert len(chunks) == 2001
    published = Counter()
    publish = VectorStore.publish_chunk_embedding_batch_under_lease

    def capture_publish(store, rows, **kwargs):
        published.update(row["chunk_id"] for row in rows)
        return publish(store, rows, **kwargs)

    monkeypatch.setattr(VectorStore, "publish_chunk_embedding_batch_under_lease", capture_publish)
    remaining = len(chunks)
    runs = 0
    while remaining > 0:
        report, fields = _run_backfill(engine)
        new_remaining = int(fields["remaining"])
        assert new_remaining < remaining, report
        remaining = new_remaining
        runs += 1

    assert runs >= 2
    assert any(
        any(text.startswith("Part ") for doc in inputs for text in doc)
        and any(text.startswith("Short message ") for doc in inputs for text in doc)
        for inputs in transport.calls
    )
    assert published == Counter(chunks.keys())
    _assert_stored_vectors(engine, chunks, transport)
    assert len(transport.rejections) == 0


def test_runner_dispatches_each_piece_and_releases_the_poison_row(tmp_path, monkeypatch):
    long_sentence = "a" * 601 + ".\n"
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, [long_sentence + "poison", "a", "b", "c"], reject=_contains_poison,
    )
    chunk_id_by_text = {text: chunk_id for chunk_id, text in chunks.items()}
    dispatches = []
    mark_dispatched = command._mark_dispatched

    def capture_dispatch(conn, identity, lease, ids, request_id, **kwargs):
        result = mark_dispatched(conn, identity, lease, ids, request_id, **kwargs)
        dispatches.append((tuple(ids), request_id))
        return result

    monkeypatch.setattr(command, "_mark_dispatched", capture_dispatch)

    def check_dispatch(*, payload, **kwargs):
        assert len(dispatches) == len(transport.calls) + 1
        ids, request_id = dispatches[-1]
        assert ids == tuple(chunk_id_by_text[text] for doc in payload["inputs"] for text in doc)
        with closing(sqlite3.connect(engine._store.db_path, timeout=0)) as conn:
            # A separate writer can begin while the provider runs. Its read sees
            # the committed dispatch for precisely the rows on the wire.
            conn.execute("BEGIN IMMEDIATE")
            assert {row: value for row, value in _inflight(conn).items() if value[0] == "dispatched"} == {
                row: ("dispatched", request_id) for row in ids
            }
            conn.rollback()
        return transport(payload=payload, **kwargs)

    provider = VoyageProvider(_MODEL, transport=check_dispatch)
    monkeypatch.setattr(command, "resolve_provider", lambda *_args, **_kwargs: provider)
    report, fields = _run_backfill(engine)

    assert [long_sentence, "poison"] in transport.calls[0]
    assert fields["embedded"] == "4"
    assert fields["failed"] == fields["remaining"] == "1"
    assert "provider_bad_request" in report
    assert transport.rejections[-1] == [["poison"]]
    assert len({request_id for _, request_id in dispatches}) == len(dispatches) == len(transport.calls)
    _assert_stored_vectors(engine, {i: text for i, text in chunks.items() if text != "poison"}, transport)
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert _inflight(conn) == {}

    transport.reject = lambda _inputs: False
    _, fields = _run_backfill(engine)
    assert fields["embedded"] == "1" and fields["remaining"] == "0"
    assert transport.calls[-1] == [["poison"]]
    _assert_stored_vectors(engine, chunks, transport)


@pytest.mark.parametrize("chunk_count, healthy_prefix", [(32, 0), (1000, 0), (32, 8)])
def test_runner_releases_unsent_claims_when_400_budget_is_spent(
    tmp_path, monkeypatch, chunk_count, healthy_prefix,
):
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", str(chunk_count))
    messages = [f"Message {index}" for index in range(chunk_count)]
    # Manual backfill selects newest messages first.
    newest_first = messages[::-1]
    healthy = set(newest_first[:healthy_prefix])
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, messages,
        reject=lambda inputs: any(text not in healthy for doc in inputs for text in doc),
    )

    report, fields = _run_backfill(engine)

    assert transport.calls[0] == [[text] for text in newest_first]
    budget = 4 * (math.ceil(math.log2(chunk_count)) + 1)
    assert len(transport.rejections) == budget
    assert len(transport.calls) == budget + bool(healthy_prefix)
    assert fields["status"] == ("partial" if healthy_prefix else "failed")
    assert fields["embedded"] == str(healthy_prefix)
    assert fields["failed"] == fields["remaining"] == str(chunk_count - healthy_prefix)
    assert fields["in_flight"] == fields["uncertain_remote_acceptance"] == "0"
    assert "provider_bad_request:Voyage embedding request failed (400)" in report
    _assert_stored_vectors(engine, {i: text for i, text in chunks.items() if text in healthy}, transport)
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert _inflight(conn) == {}

    last_call = len(transport.calls)
    transport.reject = lambda _inputs: False
    _, fields = _run_backfill(engine)
    assert fields["status"] == "complete"
    assert fields["embedded"] == str(chunk_count - healthy_prefix)
    assert fields["remaining"] == "0"
    assert transport.calls[last_call:] == [[[text] for text in newest_first[healthy_prefix:]]]
    _assert_stored_vectors(engine, chunks, transport)


def test_runner_opens_circuit_after_two_rejected_trees(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", "32")
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, [f"Message {i}" for i in range(96)],
        reject=lambda _inputs: True, use_real_resolver=True,
    )
    embed_batches = VoyageProvider.embed_chunk_group_batches
    outcomes = []

    def observe_batch(provider, groups, *, before_dispatch=None):
        assert provider.spend_guard.max_calls == 0
        assert sum(map(len, groups)) == 32
        calls_before = len(transport.calls)
        try:
            yield from embed_batches(provider, groups, before_dispatch=before_dispatch)
        except (VoyageError, ProviderCircuitOpen) as exc:
            outcomes.append((
                type(exc), str(exc), len(transport.calls) - calls_before,
                provider.breaker._failures, provider.breaker.is_open(),
            ))
            raise

    monkeypatch.setattr(VoyageProvider, "embed_chunk_group_batches", observe_batch)
    report, fields = _run_backfill(engine)

    rejection = "Voyage embedding request failed (400)"
    assert outcomes == [
        (VoyageChunkRejectionBudgetExhausted, rejection, 24, 1, False),
        (VoyageChunkRejectionBudgetExhausted, rejection, 24, 2, True),
        (ProviderCircuitOpen, "voyage embedding circuit is cooling down", 0, 2, True),
    ]
    assert len(transport.calls) == len(transport.rejections) == 48
    assert fields["status"] == "failed"
    assert fields["embedded"] == fields["in_flight"] == fields["uncertain_remote_acceptance"] == "0"
    assert fields["remaining"] == str(len(chunks)) == "96"
    assert fields["failed"] == "64"
    # The circuit-open batch never dispatched, so it only contributes to remaining.
    assert "error" not in fields
    assert "circuit is cooling down" not in report
    assert report.count(f"reason=provider_bad_request:{rejection}") == 64
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert _inflight(conn) == {}


def test_runner_opens_circuit_after_two_fully_rejected_small_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", "8")
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, [f"Message {i}" for i in range(24)],
        reject=lambda _inputs: True, use_real_resolver=True,
    )
    embed_batches = VoyageProvider.embed_chunk_group_batches
    outcomes = []

    def observe_batch(provider, groups, *, before_dispatch=None):
        assert provider.spend_guard.max_calls == 0
        assert sum(map(len, groups)) == 8
        calls_before = len(transport.calls)
        try:
            yield from embed_batches(provider, groups, before_dispatch=before_dispatch)
        finally:
            outcomes.append((
                len(transport.calls) - calls_before,
                provider.breaker._failures,
                provider.breaker.is_open(),
            ))

    monkeypatch.setattr(VoyageProvider, "embed_chunk_group_batches", observe_batch)
    report, fields = _run_backfill(engine)

    assert outcomes == [(15, 1, False), (15, 2, True), (0, 2, True)]
    assert len(transport.calls) == len(transport.rejections) == 30
    assert fields["status"] == "failed"
    assert fields["embedded"] == fields["in_flight"] == fields["uncertain_remote_acceptance"] == "0"
    assert fields["remaining"] == str(len(chunks)) == "24"
    assert fields["failed"] == "16"
    assert report.count("reason=provider_bad_request:Voyage embedding request failed (400)") == 16
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert _inflight(conn) == {}


@pytest.mark.parametrize("lease_lost", [True, False], ids=["lease-lost", "local-error"])
def test_runner_releases_rows_when_rereservation_fails(tmp_path, monkeypatch, lease_lost):
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, ["poison", "a", "b"], reject=_contains_poison,
    )
    provider = command.resolve_provider(engine._config, for_backfill=True)
    mark_inflight = command._mark_inflight
    reservations = []

    def fail_rereservation(conn, identity, lease, ids, **kwargs):
        reservations.append(tuple(ids))
        if len(reservations) == 2:
            assert _inflight(conn) == {}
            if not lease_lost:
                raise sqlite3.OperationalError("database is locked")
            with conn:
                assert conn.execute(
                    "UPDATE metadata SET value=json_set(value, '$.owner', 'other') WHERE key=?",
                    (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
                ).rowcount == 1
        return mark_inflight(conn, identity, lease, ids, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(command, "_mark_inflight", fail_rereservation)
        report, fields = _run_backfill(engine)

    first, retried = reservations
    assert first == retried
    assert Counter(retried) == Counter(chunks.keys())
    assert len(transport.calls) == len(transport.rejections) == 1
    assert provider.breaker._failures == 0
    assert fields["status"] == "partial"
    assert fields["embedded"] == fields["failed"] == fields["in_flight"] == "0"
    assert fields["remaining"] == "3"
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        assert _inflight(conn) == {}

    if lease_lost:
        assert fields["stop_reason"] == "lease_lost"
    else:
        assert "error" not in fields
        assert "database is locked" not in report
        transport.reject = lambda _inputs: False
        _, fields = _run_backfill(engine)
        assert fields["status"] == "complete"
        assert fields["embedded"] == "3" and fields["remaining"] == "0"
        assert transport.calls == [transport.rejections[0]] * 2
        assert provider.breaker._failures == 0
        _assert_stored_vectors(engine, chunks, transport)


@pytest.mark.parametrize("status, kind", [(429, "rate_limit"), (500, "server_error"), (401, "auth")])
def test_other_failures_do_not_split(status, kind):
    calls = []
    dispatched = []

    def reject(*, payload, **_kwargs):
        calls.append(payload["inputs"])
        return HttpResponse(status, {}, b'{"detail":"provider error"}')

    provider = VoyageProvider(_MODEL, transport=reject)
    documents = [["a", "b"], ["c"]]
    with pytest.raises(VoyageError, match=rf"Voyage embedding request failed \({status}\)") as error:
        list(provider.embed_chunk_group_batches(_indexed(documents), before_dispatch=dispatched.append))

    assert (error.value.kind, error.value.status_code) == (kind, status)
    assert calls == [documents]
    assert dispatched == [(0, 1, 2)]
    assert provider.breaker._failures == (0 if kind == "auth" else 1)


def test_crash_after_reserving_rejected_rows_recovers_abandoned_claims(tmp_path, monkeypatch):
    engine, chunks, transport = _runner(
        tmp_path, monkeypatch, ["poison", "a", "b"], reject=_contains_poison,
    )
    db_path = engine._store.db_path
    mark_inflight = command._mark_inflight
    reservations = []

    class ProcessCrash(BaseException):
        pass

    def crash_after_reservation(conn, identity, lease, ids, **kwargs):
        mark_inflight(conn, identity, lease, ids, **kwargs)
        reservations.append(tuple(ids))
        if len(reservations) == 2:
            raise ProcessCrash

    with monkeypatch.context() as crash:
        crash.setattr(command, "_mark_inflight", crash_after_reservation)
        crash.setattr(command._BackfillLease, "release", lambda _lease: None)
        with pytest.raises(ProcessCrash):
            _run_backfill(engine)

    first, retried = reservations
    assert first == retried
    assert Counter(retried) == Counter(chunks.keys())
    assert len(transport.calls) == len(transport.rejections) == 1
    claimed = dict.fromkeys(chunks, ("claimed", None))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        assert _inflight(conn) == claimed
        assert conn.execute(
            "UPDATE metadata SET value=json_set(value, '$.heartbeat_at', 1) WHERE key=?",
            (command._EMBEDDING_BACKFILL_CLAIM_KEY,),
        ).rowcount == 1

    prepare = command._prepare_inflight_for_lease
    recovery = []

    def capture_prepare(conn, identity, lease):
        before = _inflight(conn)
        prepare(conn, identity, lease)
        recovery.append((before, _inflight(conn)))

    monkeypatch.setattr(command, "_prepare_inflight_for_lease", capture_prepare)
    transport.reject = lambda _inputs: False
    _, fields = _run_backfill(engine)

    assert recovery == [(claimed, {})]
    assert fields["embedded"] == "3" and fields["remaining"] == "0"
    assert len(transport.calls) == 2
    _assert_stored_vectors(engine, chunks, transport)
    with closing(sqlite3.connect(db_path)) as conn:
        assert _inflight(conn) == {}
