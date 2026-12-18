"""Boundary and transport-compatibility tests for the offline Voyage stand-in."""

from collections.abc import Sequence
from dataclasses import asdict, replace
import hashlib
import json
import os
import socket
import time

import pytest

from hermes_lcm import tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import HttpResponse, resolve_provider
from tests.behaviour.voyage_stub import FakeClock, FailureRule, VoyageCounters, VoyageStub


_PLAIN = "/v1/embeddings"
_CONTEXT = "/v1/contextualizedembeddings"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("unexpected network access in Voyage stub test")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)


def post(
    stub: VoyageStub, inputs: Sequence[str] | Sequence[Sequence[str]], *,
    contextual: bool = False, model: str | None = None, dimension: int = 1,
) -> HttpResponse:
    endpoint = _CONTEXT if contextual else _PLAIN
    field = "inputs" if contextual else "input"
    return stub(
        url=f"https://api.voyageai.com{endpoint}",
        payload={
            "model": model or ("voyage-context-4" if contextual else "voyage-4"),
            field: inputs,
            "output_dimension": dimension,
            "input_type": "document",
        },
        headers={}, timeout=1.0,
    )


def assert_cap(stub, make_inputs, limit, **request):
    for size, status in ((limit - 1, 200), (limit, 200), (limit + 1, 400)):
        assert post(stub, make_inputs(size), **request).status == status
    assert stub.counters == VoyageCounters(requests=3, successes=2, bad_requests=1, cap_violations=1)


def test_plain_input_cap():
    assert_cap(VoyageStub(), lambda size: ["item"] * size, 1_000)


@pytest.mark.parametrize("model,limit", [
    ("voyage-4-large", 120_000), ("voyage-4", 320_000),
    ("voyage-4-lite", 1_000_000), ("voyage-other", 120_000),
])
def test_plain_token_caps_by_model(model, limit):
    assert_cap(VoyageStub(count_tokens=int), lambda size: [str(size - 1), "1"], limit, model=model)


def test_contextualized_inner_list_count_cap():
    assert_cap(VoyageStub(), lambda size: [["item"]] * size, 1_000, contextual=True)


def test_contextualized_total_tokens_cap():
    assert_cap(
        VoyageStub(count_tokens=int),
        lambda size: [["30000"], ["30000"], ["30000"], [str(size - 90_000)]],
        120_000, contextual=True,
    )


def test_contextualized_chunk_count_cap():
    assert_cap(VoyageStub(), lambda size: [["x"] * size], 16_000, contextual=True)


def test_contextualized_inner_list_tokens_cap():
    assert_cap(
        VoyageStub(count_tokens=int), lambda size: [["16000", str(size - 16_000)], ["100"]],
        32_000, contextual=True,
    )


@pytest.mark.parametrize("options,inputs,request_options", [
    ({"plain_max_inputs": 1}, ["1", "1"], {}),
    ({"plain_token_caps": {"voyage-4": 1}}, ["2"], {}),
    ({"plain_default_token_cap": 1}, ["2"], {"model": "voyage-other"}),
    ({"context_max_inner_lists": 1}, [["1"], ["1"]], {"contextual": True}),
    ({"context_max_tokens": 1}, [["1"], ["1"]], {"contextual": True}),
    ({"context_max_chunks": 1}, [["1", "1"]], {"contextual": True}),
    ({"context_max_inner_list_tokens": 1}, [["1", "1"]], {"contextual": True}),
])
def test_caps_can_be_overridden(options, inputs, request_options):
    stub = VoyageStub(count_tokens=int, **options)
    assert post(stub, inputs, **request_options).status == 400
    assert stub.counters.cap_violations == 1


def test_model_override_keeps_other_model_defaults():
    stub = VoyageStub(count_tokens=int, plain_token_caps={"voyage-4": 1})
    assert post(stub, ["320000"], model="voyage-4-lite").status == 200


@pytest.mark.parametrize("bucket_options,cost,accepted,retry_after", [
    ({"tokens_per_minute": 100, "requests_per_minute": None}, "53", 1, 4),
    ({"tokens_per_minute": None, "requests_per_minute": 2}, "1", 2, 30),
])
def test_buckets_refill_with_fake_time(bucket_options, cost, accepted, retry_after):
    clock = FakeClock()
    stub = VoyageStub(count_tokens=int, clock=clock.now, **bucket_options)
    started = time.monotonic()
    for _ in range(accepted):
        assert post(stub, [cost]).status == 200
    limited = post(stub, [cost])
    assert limited.status == 429
    assert limited.headers == {"Retry-After": str(retry_after)}
    clock.advance(retry_after - 1)
    almost = post(stub, [cost])
    assert almost.status == 429
    assert almost.headers == {"Retry-After": "1"}
    clock.advance(1)
    assert post(stub, [cost]).status == 200
    assert stub.counters == VoyageCounters(requests=accepted + 3, successes=accepted + 1, rate_limited=2)
    assert time.monotonic() - started < 1.0


def test_buckets_charge_only_requests_that_fit_both():
    clock = FakeClock()
    stub = VoyageStub(count_tokens=int, clock=clock.now, tokens_per_minute=60, requests_per_minute=2)
    assert post(stub, ["30"]).status == 200
    assert post(stub, ["50"]).headers == {"Retry-After": "20"}  # Only tokens are short.
    assert post(stub, ["30"]).status == 200
    assert post(stub, ["50"]).headers == {"Retry-After": "50"}  # Both are short.
    clock.advance(30)
    assert post(stub, ["50"]).headers == {"Retry-After": "20"}  # A request slot is now free.
    clock.advance(20)
    assert post(stub, ["50"]).status == 200


def test_request_larger_than_bucket_can_never_fit():
    clock = FakeClock()
    stub = VoyageStub(clock=clock.now, count_tokens=int, tokens_per_minute=5)
    for _ in range(4):
        response = post(stub, ["6"])
        assert response.status == 429
        retry_after = int(response.headers["Retry-After"])
        assert retry_after > 0
        clock.advance(retry_after)
    assert stub.counters == VoyageCounters(requests=4, rate_limited=4)


@pytest.mark.parametrize("outcome", [400, 401, 429, 500, 503, ConnectionError, TimeoutError])
@pytest.mark.parametrize("once", [True, False])
def test_failures_by_predicate(outcome, once):
    stub = VoyageStub(failures=[FailureRule(
        outcome, predicate=lambda request: request.payload["input"] == ["trigger"],
        retry_after=17, once=once,
    )])
    assert post(stub, ["other"]).status == 200
    hits = 1 if once else 2
    for _ in range(hits):
        if isinstance(outcome, int):
            response = post(stub, ["trigger"])
            assert response.status == outcome
            expected_headers = {"Retry-After": "17"} if outcome == 429 else {}
            assert response.headers == expected_headers
            assert stub.log[-1].status == outcome
        else:
            with pytest.raises(outcome, match="synthetic Voyage transport failure"):
                post(stub, ["trigger"])
            assert stub.log[-1].status is None
            assert stub.log[-1].transport_error == outcome.__name__
    if once:
        assert post(stub, ["trigger"]).status == 200
    assert stub.counters == VoyageCounters(
        requests=3, successes=3 - hits, bad_requests=hits if outcome == 400 else 0,
        rate_limited=hits if outcome == 429 else 0, injected_failures=hits,
    )


def test_failure_by_request_sequence():
    stub = VoyageStub(failures=[FailureRule(503, sequence=2)])
    assert [post(stub, ["same"]).status for _ in range(3)] == [200, 503, 200]
    assert [entry.sequence for entry in stub.log] == [1, 2, 3]
    assert stub.counters.injected_failures == 1


@pytest.mark.parametrize("contextual", [False, True])
def test_vectors_are_deterministic_text_only_and_sized(contextual):
    words = ["alpha", "beta", "alpha"]
    inputs = [words[:2], words[2:]] if contextual else words

    def vectors(stub):
        body = json.loads(post(stub, inputs, dimension=37, contextual=contextual).body)
        rows = [row for group in body["data"] for row in group["data"]] if contextual else body["data"]
        assert body["usage"] == {"total_tokens": sum(map(len, words))}
        return [row["embedding"] for row in rows]

    first, second, repeated = vectors(VoyageStub(count_tokens=len))
    assert [first, second, repeated] == vectors(VoyageStub(count_tokens=len))
    assert first == repeated
    assert first != second
    for vector in (first, second):
        assert len(vector) == 37
        assert sum(value * value for value in vector) == pytest.approx(1.0)


def test_real_provider_maps_vectors_to_text_on_both_endpoints(monkeypatch):
    monkeypatch.setenv("VOYAGE_API_KEY", "voyage-stub-test-key")
    stub = VoyageStub()
    plain = stub.make_provider("voyage-4")
    context = stub.make_provider("voyage-context-4")
    words = ["alpha", "beta", "gamma"]
    expected = [
        row["embedding"] for row in json.loads(post(stub, words, dimension=1024).body)["data"]
    ]
    assert len({tuple(vector) for vector in expected}) == len(words)
    assert plain.embed_documents(words) == expected
    assert plain.last_usage_tokens == sum(map(tokens.count_tokens, words))
    assert context.embed_contextualized([[words[2], words[0]], [words[1], words[2]]]) == [
        [expected[2], expected[0]], [expected[1], expected[2]],
    ]
    assert context.last_usage_tokens == sum(map(tokens.count_tokens, [*words, words[2]]))
    assert [entry.endpoint for entry in stub.log] == [_PLAIN, _PLAIN, _CONTEXT]
    assert [entry.model for entry in stub.log] == ["voyage-4", "voyage-4", "voyage-context-4"]


def test_resolved_provider_retries_with_fake_sleep_and_installation_restores(monkeypatch):
    clock = FakeClock()
    stub = VoyageStub(clock=clock.now, failures=[FailureRule(429, sequence=1, retry_after=2)])
    config = LCMConfig(embedding_provider="voyage", embedding_model="voyage-4")
    chunk_config = replace(config, embedding_model="voyage-context-4")
    monkeypatch.setenv("VOYAGE_API_KEY", "original-test-sentinel")
    with pytest.raises(RuntimeError, match="using this stub"):
        stub.verify_transport(config)
    started = time.monotonic()
    with stub.installed(sleeper=clock.advance):
        stub.verify_transport(config)
        assert os.environ["VOYAGE_API_KEY"] == "voyage-stub-test-key"
        assert len(resolve_provider(config).embed_query("text")) == 1024
        assert len(resolve_provider(chunk_config, for_backfill=True).embed_contextualized([["text"]])) == 1
    assert [(entry.time, entry.status) for entry in stub.log] == [(0, 429), (2, 200), (2, 200)]
    assert time.monotonic() - started < 1.0
    assert os.environ["VOYAGE_API_KEY"] == "original-test-sentinel"
    with pytest.raises(RuntimeError, match="using this stub"):
        stub.verify_transport(config)


def test_request_log_contains_counts_and_hashes_only(tmp_path):
    clock = FakeClock()
    clock.advance(4.5)
    log_path = tmp_path / "requests.jsonl"
    stub = VoyageStub(clock=clock.now, count_tokens=len, log_path=log_path)
    groups = [["secret synthetic alpha", "secret synthetic beta"], ["secret synthetic gamma"]]
    texts = [text for group in groups for text in group]
    assert post(stub, groups, contextual=True).status == 200
    (record,) = stub.log
    assert (record.sequence, record.time, record.endpoint, record.model) == (1, 4.5, _CONTEXT, "voyage-context-4")
    assert (record.inner_lists, record.chunks, record.tokens, record.status, record.retry_after) == (
        2, 3, sum(map(len, texts)), 200, None,
    )
    assert record.text_hashes == tuple(hashlib.sha256(text.encode()).hexdigest()[:12] for text in texts)
    payload = log_path.read_text(encoding="utf-8")
    assert json.loads(payload) == {**asdict(record), "text_hashes": list(record.text_hashes)}
    assert all(text not in payload and text not in repr(stub.log) for text in texts)
