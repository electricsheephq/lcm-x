"""One rejected chunk must not keep its batch neighbours from being embedded (#3751).

The OpenAI-compatible and Ollama chunk backfill sent a whole batch in one request. A
lone sentence longer than the chunking target stays one chunk, so an unbroken string
past the model's input limit made the provider reject the request with HTTP 400 and no
chunk in the batch got a vector. Like Voyage since #3235, both providers now retry a
rejected request in smaller pieces: only the chunk the provider rejects stays without
a vector, recorded as failed and never marked embedded or truncated.
"""

from __future__ import annotations

import json
import math
import sqlite3
import struct
import threading
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from hermes_lcm import chunking, command, embedding_maintenance, embedding_provider
from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import (
    ChunkDispatchCallbacks,
    EmbeddingProviderError,
    HttpResponse,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from hermes_lcm.tokens import count_tokens
from hermes_lcm.vector_store import VectorStore
from tests.test_chunk_backfill import _seed_messages

pytestmark = pytest.mark.issue(3751)

_APPLY = "embed backfill --corpus chunks --apply --confirm-raw-text --limit 2000"
# The limit OpenRouter's openai/text-embedding-3-small reported in the issue.
_MODEL_INPUT_LIMIT = 8192
# The issue's reproduction: one unbroken 40,000-character string, about 10,000 tokens.
_OVERSIZED = "x" * 40_000


def _over_limit(texts):
    # _OVERSIZED is rejected by name: its token count depends on whether the
    # optional tokenizer is installed.
    return any(text == _OVERSIZED or count_tokens(text) > _MODEL_INPUT_LIMIT for text in texts)


class _Transport:
    """An offline embeddings endpoint that rejects a whole request with HTTP 400."""

    def __init__(self, provider_name, *, reject=_over_limit, status=400):
        self.provider_name = provider_name
        self.reject = reject
        self.status = status
        self.vectors = {}
        self.calls = []
        self.rejections = []

    def vector(self, text):
        return self.vectors.setdefault(text, (float(len(self.vectors) + 1), 1.0))

    def __call__(self, *, payload, **_kwargs):
        texts = list(payload["input"])
        self.calls.append(texts)
        if self.reject(texts):
            self.rejections.append(texts)
            return HttpResponse(self.status, {}, b'{"error":"maximum input length is 8192 tokens"}')
        vectors = [list(self.vector(text)) for text in texts]
        if self.provider_name == "ollama":
            body = {"embeddings": vectors}
        else:
            body = {"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}
        return HttpResponse(200, {}, json.dumps(body).encode())


def _provider(provider_name, transport, monkeypatch):
    if provider_name == "ollama":
        return OllamaProvider("nomic-embed-text", transport=transport, timeout=120.0)
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "test-key")
    return OpenAICompatibleProvider(
        "text-embedding-3-small", base_url="https://embeddings.invalid/v1",
        transport=transport, timeout=120.0,
    )


_PROVIDERS = pytest.mark.parametrize("provider_name", ["openai-compatible", "ollama"])


class _Hooks:
    def __init__(self):
        self.dispatches = []
        self.rejections = []

    def callbacks(self):
        return ChunkDispatchCallbacks(
            lambda indexes: self.dispatches.append(tuple(indexes)),
            lambda exc, will_retry: self.rejections.append((self.dispatches[-1], will_retry, exc)),
        )


# ---------------------------------------------------------------- provider


@_PROVIDERS
@pytest.mark.parametrize("position", [0, 2, 4])
def test_rejected_request_is_retried_in_smaller_pieces(provider_name, monkeypatch, position):
    texts = ["alpha", "bravo", "charlie", "delta", "echo"]
    texts[position] = _OVERSIZED
    transport = _Transport(provider_name)
    provider = _provider(provider_name, transport, monkeypatch)
    hooks = _Hooks()

    batches = list(provider.embed_document_batches(texts, before_dispatch=hooks.callbacks()))

    embedded = {i: v for batch in batches for i, v in zip(batch.indexes, batch.vectors)}
    assert embedded == {
        i: transport.vectors[text] for i, text in enumerate(texts) if i != position
    }
    # Every request on the wire was announced first, and no index was sent twice
    # after it was accepted.
    assert hooks.dispatches == [tuple(range(len(texts))), *hooks.dispatches[1:]]
    assert len(hooks.dispatches) == len(transport.calls)
    assert [pieces for pieces, will_retry, _ in hooks.rejections if not will_retry] == [(position,)]
    assert all(
        getattr(exc, "status_code", None) == 400 for _, _, exc in hooks.rejections
    )
    assert transport.rejections[-1] == [_OVERSIZED]
    # A definitive rejection of one item is not a provider outage.
    assert provider.breaker.is_open() is False
    assert provider.breaker._failures == 0


@_PROVIDERS
def test_a_plain_dispatch_hook_keeps_one_request(provider_name, monkeypatch):
    # Callers that cannot settle a rejection per piece (the summary corpus) keep the
    # single request and see the provider's 400 unchanged.
    transport = _Transport(provider_name)
    provider = _provider(provider_name, transport, monkeypatch)
    dispatches = []

    with pytest.raises(EmbeddingProviderError) as raised:
        list(provider.embed_document_batches(["alpha", _OVERSIZED], before_dispatch=dispatches.append))

    assert getattr(raised.value, "status_code", None) == 400
    assert dispatches == [(0, 1)]
    assert len(transport.calls) == 1


@_PROVIDERS
@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_other_failures_do_not_split(provider_name, monkeypatch, status):
    transport = _Transport(provider_name, status=status)
    provider = _provider(provider_name, transport, monkeypatch)
    hooks = _Hooks()

    with pytest.raises(EmbeddingProviderError):
        list(provider.embed_document_batches(["alpha", _OVERSIZED], before_dispatch=hooks.callbacks()))

    assert len(transport.calls) == 1
    assert hooks.rejections == []


@_PROVIDERS
@pytest.mark.parametrize("count, healthy", [(32, 0), (32, 8)])
def test_persistent_rejections_stop_at_the_budget(provider_name, monkeypatch, count, healthy):
    texts = [f"chunk {i}" for i in range(count)]
    keep = set(texts[:healthy])
    transport = _Transport(provider_name, reject=lambda inputs: any(t not in keep for t in inputs))
    provider = _provider(provider_name, transport, monkeypatch)
    hooks = _Hooks()
    batches = []

    with pytest.raises(embedding_provider.ChunkRejectionBudgetExhausted) as raised:
        for batch in provider.embed_document_batches(texts, before_dispatch=hooks.callbacks()):
            batches.append(batch)

    budget = 4 * (math.ceil(math.log2(count)) + 1)
    assert len(transport.rejections) == budget
    assert raised.value.status_code == 400
    embedded = {i for batch in batches for i in batch.indexes}
    assert embedded == set(range(healthy))
    # Rejections before the last were settled through the callbacks; the last request
    # and every piece never sent go back to the caller, so each index ends up in
    # exactly one place.
    settled = [i for pieces, will_retry, _ in hooks.rejections if not will_retry for i in pieces]
    last_request = list(hooks.dispatches[-1])
    pending = list(raised.value.pending_indexes)
    assert len(hooks.rejections) == budget - 1
    assert sorted([*embedded, *settled, *last_request, *pending]) == list(range(count))


# ---------------------------------------------------------------- chunk backfill


def _runner(tmp_path, monkeypatch, provider_name, messages):
    # The default 32-chunk batches.
    monkeypatch.delenv("LCM_EMBEDDING_BACKFILL_BATCH_SIZE", raising=False)
    db_path = tmp_path / "backfill.db"
    model = "nomic-embed-text" if provider_name == "ollama" else "text-embedding-3-small"
    config = LCMConfig(
        database_path=str(db_path), embeddings_enabled=True,
        embedding_provider=provider_name, embedding_model=model,
    )
    engine = SimpleNamespace(_config=config, _store=SimpleNamespace(db_path=db_path))
    _seed_messages(
        engine,
        [(i, "test-session", "history", "user", text, float(i))
         for i, text in enumerate(messages, 1)],
        register=False,
    )
    revision = "" if provider_name == "ollama" else "privacy:off"
    with closing(VectorStore(db_path, config=config)) as store:
        store.register_profile(model, provider_name, 2, revision=revision, task="chunk")
    chunks = {
        chunk.chunk_id: chunk.text
        for i, text in enumerate(messages, 1)
        for chunk in chunking.chunk_message(i, "user", text)
    }
    transport = _Transport(provider_name)
    provider = _provider(provider_name, transport, monkeypatch)
    monkeypatch.setattr(command, "resolve_provider", lambda *_args, **_kwargs: provider)
    return engine, chunks, transport


def _run_backfill(engine):
    report = command.handle_lcm_command(_APPLY, engine)
    fields = dict(line.split(": ", 1) for line in report.splitlines() if ": " in line)
    assert fields.get("status") in {"complete", "partial", "failed"}, report
    return report, fields


def _stored_ids(engine):
    with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
        rows = store._conn.execute("SELECT chunk_id, vec FROM lcm_chunk_vectors").fetchall()
    assert len(rows) == len({row[0] for row in rows})
    return {chunk_id for chunk_id, vec in rows if len(struct.unpack("<2f", vec)) == 2}


def _identity(engine):
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return command._chunk_current_profile(conn)["identity_hash"]


def _inflight(engine):
    with closing(sqlite3.connect(engine._store.db_path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM lcm_embedding_backfill_inflight").fetchone()[0]


@_PROVIDERS
def test_backfill_embeds_the_neighbours_of_an_oversized_chunk(tmp_path, monkeypatch, provider_name):
    # The maintainer's measurement: 40 short messages and the oversized string, with
    # the default 32-chunk requests.
    assert command._embedding_backfill_batch_size() == 32
    messages = [f"Short message {i}." for i in range(40)]
    messages.insert(20, _OVERSIZED)
    engine, chunks, transport = _runner(tmp_path, monkeypatch, provider_name, messages)
    oversized = {chunk_id for chunk_id, text in chunks.items() if text == _OVERSIZED}
    assert len(oversized) == 1 and len(chunks) == 41

    report, fields = _run_backfill(engine)

    assert any(_OVERSIZED in call and len(call) > 1 for call in transport.calls)
    assert fields["status"] == "partial", report
    assert fields["embedded"] == "40", report
    assert fields["failed"] == fields["remaining"] == "1", report
    assert fields["in_flight"] == fields["uncertain_remote_acceptance"] == "0", report
    assert "(400)" in report
    assert _stored_ids(engine) == set(chunks) - oversized
    assert _inflight(engine) == 0
    # The oversized chunk was never truncated to fit.
    assert all(_OVERSIZED in call for call in transport.calls if any(t.startswith("x") for t in call))

    # An ordinary rerun sends the oversized chunk alone. The endpoint still rejects it:
    # that is a rejection, not an unknown outcome, so it stays eligible for later runs.
    calls_before = len(transport.calls)
    report, fields = _run_backfill(engine)
    assert transport.calls[calls_before:] == [[_OVERSIZED]]
    assert fields["embedded"] == "0", report
    assert fields["failed"] == fields["remaining"] == "1", report
    assert fields["in_flight"] == fields["uncertain_remote_acceptance"] == "0", report
    assert _inflight(engine) == 0

    # Once the provider accepts it (a larger model, say), the next run embeds only it.
    transport.reject = lambda _inputs: False
    calls_before = len(transport.calls)
    report, fields = _run_backfill(engine)
    assert fields["status"] == "complete", report
    assert fields["embedded"] == "1" and fields["remaining"] == "0", report
    assert transport.calls[calls_before:] == [[_OVERSIZED]]
    assert _stored_ids(engine) == set(chunks)


@_PROVIDERS
@pytest.mark.parametrize("healthy", [0, 8])
def test_manual_run_leaves_unresolved_chunks_uncertain_when_the_budget_is_spent(
    tmp_path, monkeypatch, provider_name, healthy,
):
    # As one rejected request does without the split: the chunks the tree could not
    # resolve become uncertain, so a later ordinary run moves past them.
    messages = [f"Message {i}." for i in range(32)]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, provider_name, messages)
    # Manual backfill selects newest messages first.
    keep = set(messages[::-1][:healthy])
    transport.reject = lambda inputs: any(text not in keep for text in inputs)

    report, fields = _run_backfill(engine)

    assert len(transport.rejections) == 4 * (math.ceil(math.log2(32)) + 1)
    assert fields["status"] == "partial", report
    assert fields["embedded"] == str(healthy), report
    assert fields["failed"] == str(32 - healthy), report
    uncertain = int(fields["uncertain_remote_acceptance"])
    isolated = int(fields["remaining"])
    assert uncertain > 0 and isolated > 0 and uncertain + isolated == 32 - healthy, report
    assert fields["in_flight"] == "0", report
    assert _inflight(engine) == uncertain
    assert _stored_ids(engine) == {chunk_id for chunk_id, text in chunks.items() if text in keep}

    # The next ordinary run resends only the chunks rejected on their own.
    provider = command.resolve_provider()
    _later(provider)
    calls_before = len(transport.calls)
    report, fields = _run_backfill(engine)
    resent = {text for call in transport.calls[calls_before:] for text in call}
    assert len(resent) == isolated, report
    assert fields["uncertain_remote_acceptance"] == str(uncertain), report

    transport.reject = lambda _inputs: False
    _later(provider)
    report, fields = _run_backfill(engine)
    assert fields["embedded"] == str(isolated), report
    report = command.handle_lcm_command(_APPLY + " --retry-uncertain", engine)
    assert _stored_ids(engine) == set(chunks), report
    assert _inflight(engine) == 0


def _later(provider):
    # Runs are minutes apart: the breaker cooldown and the call-rate window have
    # passed, the one-hour rejection hold has not.
    provider.breaker.record_success()
    provider.spend_guard._calls.clear()


def _automatic_pass(engine, provider, **kwargs):
    _later(provider)
    return command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=True,
        limit=command._embedding_backfill_batch_size(), retry_uncertain=False, policy="",
        incremental=True, **kwargs,
    )


@pytest.fixture
def _no_holds():
    embedding_maintenance._CLOUD_REJECTED_UNTIL.clear()
    yield
    embedding_maintenance._CLOUD_REJECTED_UNTIL.clear()


def test_automatic_passes_hold_rejected_chunks_for_the_hour(tmp_path, monkeypatch, _no_holds):
    # The maintainer's case: 40 oversized chunks newer than 60 normal ones on Ollama.
    # main stored 36 and then sent nothing; without a hold the rejected chunks were
    # picked first and resent on every pass.
    messages = [f"Normal message {i}." for i in range(60)] + [_OVERSIZED + str(i) for i in range(40)]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, "ollama", messages)
    provider = command.resolve_provider()
    transport.reject = lambda inputs: any(text.startswith(_OVERSIZED) for text in inputs)
    normal = {chunk_id for chunk_id, text in chunks.items() if not text.startswith(_OVERSIZED)}

    requests = []
    for _ in range(6):
        calls_before = len(transport.calls)
        _automatic_pass(engine, provider)
        requests.append(len(transport.calls) - calls_before)

    assert _stored_ids(engine) == normal
    assert requests[-2:] == [0, 0], requests
    assert _inflight(engine) == 0

    # After the hour the held chunks are tried again.
    embedding_maintenance._CLOUD_REJECTED_UNTIL.clear()
    transport.reject = lambda _inputs: False
    _automatic_pass(engine, provider)
    _automatic_pass(engine, provider)
    assert _stored_ids(engine) == set(chunks)


@pytest.mark.parametrize("provider_name, cloud", [("ollama", False), ("openai-compatible", True)])
def test_automatic_pass_holds_the_unresolved_batch_when_the_budget_is_spent(
    tmp_path, monkeypatch, _no_holds, provider_name, cloud,
):
    # The maintainer's case: 96 rejected chunks newer than 32 valid ones. main
    # embedded all 32 within a few passes; every unresolved chunk must be held.
    messages = [f"Valid message {i}." for i in range(32)] + [f"Bad message {i}." for i in range(96)]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, provider_name, messages)
    provider = command.resolve_provider()
    transport.reject = lambda inputs: any(text.startswith("Bad") for text in inputs)
    valid = {chunk_id for chunk_id, text in chunks.items() if text.startswith("Valid")}

    results = [
        _automatic_pass(engine, provider, **({"cloud_catchup": True} if cloud else {}))
        for _ in range(4)
    ]

    assert _stored_ids(engine) == valid
    assert results[0]["failed"] and results[0]["uncertain"] == 0
    assert _inflight(engine) == 0
    assert len(embedding_maintenance.cloud_bad_requests(engine._store.db_path, _identity(engine))) == 96
    calls_before = len(transport.calls)
    _automatic_pass(engine, provider, **({"cloud_catchup": True} if cloud else {}))
    assert len(transport.calls) == calls_before


def test_manual_runs_move_past_rejected_chunks(tmp_path, monkeypatch):
    # The maintainer's case: 70 rejected chunks in front of 100 valid ones. main
    # stored 74 on its second manual run.
    messages = [f"Valid message {i}." for i in range(100)] + [f"Bad message {i}." for i in range(70)]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, "openai-compatible", messages)
    provider = command.resolve_provider()
    transport.reject = lambda inputs: any(text.startswith("Bad") for text in inputs)

    for _ in range(2):
        _later(provider)
        _run_backfill(engine)

    assert len(_stored_ids(engine)) >= 74


def test_the_first_request_of_a_lone_chunk_is_settled_through_the_callback(monkeypatch):
    transport = _Transport("ollama")
    provider = _provider("ollama", transport, monkeypatch)
    hooks = _Hooks()

    assert list(provider.embed_document_batches([_OVERSIZED], before_dispatch=hooks.callbacks())) == []

    assert [(pieces, will_retry) for pieces, will_retry, _ in hooks.rejections] == [((0,), False)]
    assert provider.breaker._failures == 1


@_PROVIDERS
@pytest.mark.parametrize("texts", [["alpha", _OVERSIZED, "charlie"], ["bravo", "delta"]])
def test_a_fully_rejected_tree_records_one_breaker_failure(provider_name, monkeypatch, texts):
    transport = _Transport(provider_name, reject=lambda _inputs: True)
    provider = _provider(provider_name, transport, monkeypatch)
    hooks = _Hooks()

    assert list(provider.embed_document_batches(texts, before_dispatch=hooks.callbacks())) == []

    assert len(transport.calls) == 2 * len(texts) - 1
    assert provider.breaker._failures == 1


@_PROVIDERS
def test_split_retry_splits_on_413(provider_name, monkeypatch):
    transport = _Transport(provider_name, status=413)
    provider = _provider(provider_name, transport, monkeypatch)
    hooks = _Hooks()

    batches = list(provider.embed_document_batches(["alpha", _OVERSIZED], before_dispatch=hooks.callbacks()))

    assert [batch.indexes for batch in batches] == [(0,)]
    assert [(pieces, will_retry) for pieces, will_retry, _ in hooks.rejections] == [((0, 1), True), ((1,), False)]


@_PROVIDERS
@pytest.mark.parametrize("bad_vector, error", [
    ([], "returned an empty embedding"),
    ([1.0, 2.0, 3.0], "embedding dimension changed"),
])
def test_split_pieces_keep_the_vector_checks(provider_name, monkeypatch, bad_vector, error):
    transport = _Transport(provider_name)
    provider = _provider(provider_name, transport, monkeypatch)
    # "charlie" comes back in a later piece with an empty or a different-size vector.
    transport.vectors["charlie"] = tuple(bad_vector)

    with pytest.raises(EmbeddingProviderError, match=error):
        list(provider.embed_document_batches(
            ["alpha", _OVERSIZED, "charlie"], before_dispatch=_Hooks().callbacks(),
        ))


@_PROVIDERS
def test_split_pieces_keep_the_document_prefix(provider_name, monkeypatch):
    transport = _Transport(provider_name)
    config = SimpleNamespace(embedding_document_prefix="search_document: ", embedding_query_prefix="")
    if provider_name == "ollama":
        provider = OllamaProvider("nomic-embed-text", transport=transport, timeout=120.0, config=config)
    else:
        monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "test-key")
        provider = OpenAICompatibleProvider(
            "text-embedding-3-small", base_url="https://embeddings.invalid/v1",
            transport=transport, timeout=120.0, config=config,
        )

    batches = list(provider.embed_document_batches(
        ["alpha", _OVERSIZED, "charlie"], before_dispatch=_Hooks().callbacks(),
    ))

    assert len(transport.calls) > 1
    assert all(text.startswith("search_document: ") for call in transport.calls for text in call)
    assert sorted(i for batch in batches for i in batch.indexes) == [0, 2]


def test_a_rejected_request_counts_as_dispatched_when_the_deadline_passes(tmp_path, monkeypatch):
    # The deadline passes between the first 400 and the first smaller request.
    messages = ["alpha message.", _OVERSIZED, "charlie message."]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, "openai-compatible", messages)
    provider = command.resolve_provider()
    provider.timeout = 0.5
    reject = transport.reject

    def reject_slowly(inputs):
        rejected = reject(inputs)
        if rejected:
            time.sleep(0.6)
        return rejected

    transport.reject = reject_slowly
    result = _automatic_pass(engine, provider, cloud_catchup=True)

    assert len(transport.calls) == 1
    assert result["dispatched"] is True, result
    assert _stored_ids(engine) == set()
    assert _inflight(engine) == 0


def test_a_split_retry_stops_when_the_chunk_profile_is_superseded(tmp_path, monkeypatch):
    messages = ["alpha message.", _OVERSIZED, "charlie message."]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, "openai-compatible", messages)
    reject = transport.reject

    def reject_then_switch(inputs):
        rejected = reject(inputs)
        if rejected:
            with closing(VectorStore(engine._store.db_path, config=engine._config)) as store:
                store.register_profile("other-model", "openai-compatible", 2, revision="privacy:off", task="chunk")
        return rejected

    transport.reject = reject_then_switch
    report, fields = _run_backfill(engine)

    assert len(transport.calls) == 1, report
    assert _stored_ids(engine) == set()
    assert _inflight(engine) == 0


@_PROVIDERS
def test_a_stop_request_is_honoured_before_a_retry_piece_is_sent(provider_name, monkeypatch):
    transport = _Transport(provider_name)
    provider = _provider(provider_name, transport, monkeypatch)
    dispatches = []
    stopped = []
    callbacks = ChunkDispatchCallbacks(
        lambda indexes: dispatches.append(tuple(indexes)),
        lambda exc, will_retry: stopped.append(will_retry),
        lambda: bool(stopped),
    )

    batches = list(provider.embed_document_batches(
        ["alpha", _OVERSIZED, "charlie"], before_dispatch=callbacks,
    ))

    # The rejected request was settled, and neither half was sent after the stop.
    assert batches == []
    assert stopped == [True]
    assert dispatches == [(0, 1, 2)]
    assert len(transport.calls) == 1
    assert provider.breaker._failures == 0


@_PROVIDERS
def test_backfill_sends_no_retry_piece_after_stop(tmp_path, monkeypatch, provider_name):
    messages = ["alpha message.", _OVERSIZED, "charlie message."]
    engine, chunks, transport = _runner(tmp_path, monkeypatch, provider_name, messages)
    stop_event = threading.Event()
    reject = transport.reject

    def reject_then_stop(inputs):
        rejected = reject(inputs)
        if rejected:
            stop_event.set()
        return rejected

    transport.reject = reject_then_stop

    result = command._chunk_backfill_run(
        engine._config, engine._store.db_path, apply=True, limit=2000,
        retry_uncertain=False, policy="conversational", confirm_raw_text=True,
        stop_event=stop_event,
    )

    assert len(transport.calls) == 1, result
    assert _stored_ids(engine) == set()
    # Every claim of the batch was released, none left in flight or uncertain.
    assert _inflight(engine) == 0

    transport.reject = reject
    report, fields = _run_backfill(engine)
    oversized = {chunk_id for chunk_id, text in chunks.items() if text == _OVERSIZED}
    assert fields["embedded"] == str(len(chunks) - 1), report
    assert fields["in_flight"] == fields["uncertain_remote_acceptance"] == "0", report
    assert _stored_ids(engine) == set(chunks) - oversized
