"""The client bounds what it sends to an HTTP embed route.

Why this file exists: the embed route refuses an input over its served context
window rather than truncating it (``truncate: false`` is deliberate -- a silent
cut writes a misleading vector), and the served window is a property of the
DEPLOYMENT, not of the model card. On the llmbox route, ``bge-m3`` documents a
8,192-token context and the server refuses at roughly 1.1-2.2k client tokens, so
a 21k-token summary produced HTTP 400, and one oversized summary in a batch lost
every vector in that batch. These tests pin the client-side bound, the
learn-and-shrink behaviour when the estimate is wrong, and the operator-facing
report of what was cut.
"""

from __future__ import annotations

import json

import pytest

from hermes_lcm import embedding_provider as embedding_provider_module
from hermes_lcm.command import (
    _count_provider_truncations,
    _embedding_backfill_report,
    _provider_input_bound,
)
from hermes_lcm.config import DEFAULT_EMBEDDING_MAX_INPUT_TOKENS, LCMConfig
from hermes_lcm.embedding_provider import (
    HttpResponse,
    EmbeddingCircuitBreaker,
    EmbeddingProviderError,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderInputTooLarge,
    _cut_to_token_budget,
    _refuses_input_size,
)
from hermes_lcm.tokens import count_tokens

# The real deployed rejection text (llama.cpp / the llmbox embed proxy), used to
# prove classification matches what the route actually says.
_CONTEXT_REFUSAL = {
    "error": (
        "HTTP error 400: input length exceeds the context length "
        "(llama.cpp embedding model: the model supports a maximum context "
        "length of 2048 tokens)"
    )
}


def _response(status: int, payload, headers=None) -> HttpResponse:
    return HttpResponse(status=status, headers=headers or {}, body=json.dumps(payload).encode())


def _ratio_counter(text) -> int:
    """Deterministic stand-in for the module's estimator, for boundary tests.

    ``count_tokens`` is char/4 (with script corrections) until tiktoken's
    bounded loader completes, so a fake route that refuses above a token
    threshold flips green/red with the machine's estimator state and even
    across calls inside one process. Tests that put the fake route's threshold
    between two ladder windows pin the provider's cut walk and the route's
    refusal check to this one counter instead.
    """
    return max(1, len(str(text)) // 4) if text else 0


class RoutingTransport:
    """Answers with whatever ``responder(payload)`` returns; records every call."""

    def __init__(self, responder):
        self.responder = responder
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.responder(kwargs["payload"])


def _ollama_success(count: int, dim: int = 3) -> HttpResponse:
    return _response(200, {"embeddings": [[0.1] * dim for _ in range(count)]})


def _openai_success(count: int, dim: int = 3) -> HttpResponse:
    return _response(
        200,
        {
            "data": [
                {"index": index, "embedding": [0.1] * dim} for index in range(count)
            ]
        },
    )


def _ollama(**kwargs) -> OllamaProvider:
    return OllamaProvider("bge-m3", sleeper=lambda _delay: None, **kwargs)


# --------------------------------------------------------------------------
# the cut itself


@pytest.mark.parametrize(
    "text",
    [
        "alpha bravo charlie " * 4000,          # ordinary English prose
        "标" * 6000,                              # CJK: a real tokenizer counts far more
        "x" * 40000,                              # one unbreakable run, no boundaries
        "short",                                  # under budget: untouched
    ],
)
@pytest.mark.parametrize("budget", [1, 7, 100, 1024])
def test_cut_never_exceeds_the_budget_it_was_given(text, budget):
    cut, before, after = _cut_to_token_budget(text, budget)
    assert text.startswith(cut)
    assert count_tokens(cut) <= budget
    assert before == count_tokens(text)
    if count_tokens(text) <= budget:
        assert cut == text and after == before
    else:
        assert len(cut) < len(text)


def test_cut_prefers_a_word_boundary_over_a_severed_word():
    text = "alpha bravo charlie delta " * 2000
    cut, _before, _after = _cut_to_token_budget(text, 100)
    # The window ends on a boundary, so the last embedded word is a whole word.
    assert cut[-1] != " "
    assert text[len(cut)].isspace()


def test_zero_budget_disables_the_bound():
    text = "alpha bravo charlie " * 4000
    cut, before, after = _cut_to_token_budget(text, 0)
    assert cut == text
    assert after == before


def test_size_refusal_markers_match_the_route_and_exclude_rate_limits():
    assert _refuses_input_size(json.dumps(_CONTEXT_REFUSAL).encode(), status=400)
    assert _refuses_input_size(b'{"error":"input (30000 tokens) is too large to process"}', status=400)
    assert _refuses_input_size(b'{"error":"prompt is too long: 40000 tokens"}', status=400)
    # llama.cpp answers a real size refusal with a 500; size classification
    # keeps up with that (only 429 is excluded, see the test below).
    assert _refuses_input_size(b'{"error":"input (30000 tokens) is too large to process"}', status=500)
    # A rate limit is a healthy route under load, not a size verdict: it must
    # not be reclassified, or the retry ladder would mask real backpressure.
    assert not _refuses_input_size(b'{"error":"rate limit reached for this deployment"}', status=400)
    assert not _refuses_input_size(b'{"error":"quota exceeded, upgrade your plan"}', status=400)
    assert not _refuses_input_size(b'{"error":"model not found: bge-m3"}', status=400)


def test_a_429_is_never_a_size_refusal_whatever_its_body_says():
    # Swarm review finding: a per-minute token quota message matches the
    # too-many-tokens marker. Classified as a size refusal it would bypass the
    # availability breaker and burn the window-shrink resends on a verdict the
    # Retry-After header already answers. The status, not the prose, decides.
    body = json.dumps(
        {"error": "Too many tokens per minute for this deployment"}
    ).encode()
    assert _refuses_input_size(body, status=400)  # marker works on size statuses
    assert not _refuses_input_size(body, status=429)


def test_a_429_on_the_wire_stays_a_breaker_eligible_rate_limit():
    # End-to-end pin of the same rule: a 429 with a token-quota body must come
    # back as a plain route failure carrying status_code/retry_after_s for the
    # cloud catch-up bookkeeping, with no shrink resends burned.
    breaker = EmbeddingCircuitBreaker(failure_threshold=2, cooldown_seconds=300.0)
    transport = RoutingTransport(
        lambda payload: _response(
            429,
            {"error": "Too many tokens per minute for this deployment"},
            headers={"Retry-After": "7"},
        )
    )
    provider = _ollama(
        transport=transport,
        breaker=breaker,
        config=LCMConfig(embedding_max_input_tokens=1024),
    )

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed_documents(["alpha bravo charlie " * 4000])

    assert not isinstance(exc_info.value, ProviderInputTooLarge)
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_s == 7.0
    assert len(transport.calls) == 1  # one request: no shrink ladder ran
    assert breaker.is_open() is False  # failure counted, not swallowed
    with pytest.raises(EmbeddingProviderError):
        provider.embed_documents(["alpha bravo charlie " * 4000])
    assert breaker.is_open() is True  # breaker-eligible after the threshold


# --------------------------------------------------------------------------
# documents are bounded before the payload is built


def test_oversized_documents_are_cut_before_dispatch_and_reported():
    seen: list[list[str]] = []

    def responder(payload):
        seen.append(list(payload["input"]))
        return _ollama_success(len(payload["input"]))

    transport = RoutingTransport(responder)
    provider = _ollama(
        transport=transport, config=LCMConfig(embedding_max_input_tokens=64)
    )
    texts = ["alpha bravo charlie " * 4000, "short one", "delta echo " * 3000]

    vectors = provider.embed_documents(texts)

    assert len(vectors) == 3
    assert transport.calls[0]["payload"]["truncate"] is False
    for sent in seen[0]:
        assert count_tokens(sent) <= 64
    assert seen[0][1] == texts[1]  # a document inside the window is sent whole
    records = provider.last_truncated_documents
    assert [record.index for record in records] == [0, 2]
    assert records[0].tokens_before > records[0].tokens_after
    assert records[0].tokens_after <= 64
    assert records[0].window_tokens == 64


def test_bound_applies_to_queries_and_excludes_the_prefix_slop():
    def responder(payload):
        return _ollama_success(len(payload["input"]))

    transport = RoutingTransport(responder)
    provider = _ollama(
        transport=transport,
        config=LCMConfig(embedding_max_input_tokens=32, embedding_query_prefix="q: "),
    )

    vector = provider.embed_query("foxtrot " * 5000)

    assert len(vector) == 3
    sent = transport.calls[0]["payload"]["input"][0]
    assert sent.startswith("q: ")
    assert count_tokens(sent) <= 32


def test_a_disabled_bound_sends_the_document_whole():
    def responder(payload):
        return _ollama_success(len(payload["input"]))

    transport = RoutingTransport(responder)
    provider = _ollama(
        transport=transport, config=LCMConfig(embedding_max_input_tokens=0)
    )
    text = "alpha bravo charlie " * 4000

    provider.embed_documents([text])

    assert transport.calls[0]["payload"]["input"] == [text]
    assert provider.last_truncated_documents == []
    assert _provider_input_bound(provider) == 0


def test_default_bound_is_below_the_measured_deployed_ceiling():
    # Measured 2026-11-28 on the llmbox llama.cpp route: real summaries were
    # accepted up to ~1,120-1,870 client tokens and refused from ~1,495-2,174.
    # The default sits under the smallest accepted boundary so a first run does
    # not have to discover the ceiling by failing.
    assert 0 < DEFAULT_EMBEDDING_MAX_INPUT_TOKENS <= 1024
    provider = _ollama(
        transport=RoutingTransport(lambda payload: _ollama_success(1)),
        config=LCMConfig(),
    )
    assert provider.input_token_limit == DEFAULT_EMBEDDING_MAX_INPUT_TOKENS


# --------------------------------------------------------------------------
# when the estimate is still too optimistic


def test_size_refusal_halves_the_window_and_resends_the_same_indexes(monkeypatch):
    # Boundary test: the fake route's 256-token refusal line sits between two
    # ladder windows, so both sides count with one pinned counter (see
    # _ratio_counter) instead of the machine's stateful estimator.
    monkeypatch.setattr(
        embedding_provider_module, "count_tokens", _ratio_counter
    )
    dispatched: list[tuple[int, ...]] = []
    seen: list[list[str]] = []

    def responder(payload):
        inputs = list(payload["input"])
        seen.append(inputs)
        if _ratio_counter(inputs[0]) > 256:
            return _response(400, _CONTEXT_REFUSAL)
        return _ollama_success(len(inputs))

    transport = RoutingTransport(responder)
    provider = _ollama(
        transport=transport, config=LCMConfig(embedding_max_input_tokens=1024)
    )
    texts = ["alpha bravo charlie " * 4000, "short"]

    batches = list(
        provider.embed_document_batches(
            texts, before_dispatch=lambda indexes: dispatched.append(tuple(indexes))
        )
    )

    assert len(batches) == 1
    assert batches[0].indexes == (0, 1)
    # Durable dispatch happens once: the refusal accepted nothing, so re-marking
    # the same rows would look like a second remote acceptance to the ledger.
    assert dispatched == [(0, 1)]
    # 1024 refused, 512 refused, 256 accepted: the window is learned, not guessed.
    assert len(seen) == 3
    assert _ratio_counter(seen[1][0]) <= 512
    assert _ratio_counter(seen[2][0]) <= 256
    assert provider.input_token_limit == 1024  # configured limit is unchanged ...
    assert provider._input().window_tokens == 256  # ... the learned window shrank


def test_the_shrink_ladder_stops_at_the_floor_instead_of_embedding_a_stub():
    # Below the floor a vector is a heading, not a summary. Better to fail the
    # row with a named reason than to write a confident-looking embedding of a
    # sentence fragment and let recall rank it against real content.
    def responder(payload):
        return _response(400, _CONTEXT_REFUSAL)

    transport = RoutingTransport(responder)
    provider = _ollama(
        transport=transport, config=LCMConfig(embedding_max_input_tokens=128)
    )

    with pytest.raises(ProviderInputTooLarge):
        provider.embed_documents(["alpha bravo charlie " * 4000])

    assert len(transport.calls) == 1  # already at the floor: no ladder to climb
    assert provider._input().window_tokens == 128


def test_a_configured_window_below_the_floor_fails_without_shrinking():
    # Floor semantics pinned to the docs (operator guide, MAX_INPUT_TOKENS):
    # the shrink floor is min(128, window), so a configured window below 128
    # leaves nothing to halve -- the first size refusal fails the row at once
    # instead of embedding heading-sized text under the floor.
    transport = RoutingTransport(lambda payload: _response(400, _CONTEXT_REFUSAL))
    provider = _ollama(
        transport=transport, config=LCMConfig(embedding_max_input_tokens=64)
    )

    with pytest.raises(ProviderInputTooLarge):
        provider.embed_documents(["alpha bravo charlie " * 4000])

    assert len(transport.calls) == 1
    assert provider._input().window_tokens == 64


def test_persistent_refusal_reports_input_too_large_without_echoing_text():
    def responder(payload):
        # Providers echo the offending document in error bodies; nothing of it
        # may reach the exception an operator reads or the report it feeds.
        body = dict(_CONTEXT_REFUSAL)
        body["echo"] = payload["input"][0][:200]
        return _response(400, body)

    transport = RoutingTransport(responder)
    provider = _ollama(
        transport=transport, config=LCMConfig(embedding_max_input_tokens=1024)
    )

    with pytest.raises(ProviderInputTooLarge) as exc_info:
        provider.embed_documents(["CANARY-SECRET " * 4000])

    message = str(exc_info.value)
    assert "CANARY" not in message
    assert "LCM_EMBEDDING_MAX_INPUT_TOKENS" in message
    assert exc_info.value.status == 400
    assert len(transport.calls) == 4  # first try + three halvings: 1024/512/256/128
    assert provider._input().window_tokens == 128


def test_size_refusal_does_not_trip_the_availability_breaker():
    # A too-large input is the client's fault, not the route's health. Feeding
    # the breaker these would open the circuit mid-backfill and take summary
    # recall down with it.
    breaker = EmbeddingCircuitBreaker(failure_threshold=2, cooldown_seconds=300.0)
    transport = RoutingTransport(lambda payload: _response(400, _CONTEXT_REFUSAL))
    provider = _ollama(
        transport=transport,
        breaker=breaker,
        config=LCMConfig(embedding_max_input_tokens=1024),
    )

    with pytest.raises(ProviderInputTooLarge):
        provider.embed_documents(["alpha bravo charlie " * 4000])

    assert breaker.allows() is True
    assert breaker.is_open() is False


def test_a_broken_route_is_still_a_route_failure():
    breaker = EmbeddingCircuitBreaker(failure_threshold=2, cooldown_seconds=300.0)
    transport = RoutingTransport(lambda payload: _response(500, {"error": "boom"}))
    provider = _ollama(transport=transport, breaker=breaker)

    with pytest.raises(EmbeddingProviderError) as exc_info:
        provider.embed_query("hello")

    assert not isinstance(exc_info.value, ProviderInputTooLarge)
    assert "500" in str(exc_info.value)
    assert breaker.is_open() is False
    with pytest.raises(EmbeddingProviderError):
        provider.embed_query("hello")
    assert breaker.is_open() is True


def test_openai_compatible_route_is_bounded_the_same_way(monkeypatch):
    monkeypatch.setenv("LCM_EMBEDDING_API_KEY", "test-key")
    # Same boundary-pinning as the ollama ladder test: the fake route refuses
    # at 128 tokens while the configured window is 256, and that line is only
    # exact when both the cut walk and the refusal check share one counter.
    monkeypatch.setattr(
        embedding_provider_module, "count_tokens", _ratio_counter
    )
    seen: list[list[str]] = []

    def responder(payload):
        seen.append(list(payload["input"]))
        if any(_ratio_counter(item) > 128 for item in payload["input"]):
            return _response(400, _CONTEXT_REFUSAL)
        return _openai_success(len(payload["input"]))

    transport = RoutingTransport(responder)
    provider = OpenAICompatibleProvider(
        "BAAI/bge-m3",
        base_url="https://embed.internal/v1",
        transport=transport,
        sleeper=lambda _delay: None,
        config=LCMConfig(embedding_max_input_tokens=256),
    )

    vectors = provider.embed_documents(["alpha bravo charlie " * 4000])

    assert len(vectors) == 1
    # 256 refused, 128 accepted: the same ladder on the other HTTP provider.
    assert len(seen) == 2
    assert _ratio_counter(seen[-1][0]) <= 128


# --------------------------------------------------------------------------
# the card's acceptance shapes


@pytest.mark.parametrize("served_tokens, summary_tokens", [(8192, 12_002), (1_120, 38_000)])
def test_a_summary_larger_than_the_route_still_embeds(served_tokens, summary_tokens):
    """A 12k-token summary against the model-card window; a 38k one against the
    route that is actually deployed. Both must embed without a 413/400 escaping.

    ``summary_tokens`` is a token count, so the fixture text is built to measure
    that big in the same counter the bound uses rather than by guessing a length.
    """
    filler = "alpha bravo charlie delta "
    summary = (filler * (summary_tokens // count_tokens(filler) + 1))[: summary_tokens * 4]
    while count_tokens(summary) < summary_tokens:
        summary += filler
    assert count_tokens(summary) >= summary_tokens

    refused: list[int] = []

    def responder(payload):
        sizes = [count_tokens(item) for item in payload["input"]]
        if max(sizes) > served_tokens:
            refused.append(max(sizes))
            return _response(413, {"error": f"input ({max(sizes)} tokens) is too large to process"})
        return _ollama_success(len(payload["input"]))

    transport = RoutingTransport(responder)
    provider = _ollama(transport=transport, config=LCMConfig())

    vectors = provider.embed_documents([summary])

    assert len(vectors) == 1
    assert refused == []  # the client never offered the route an oversized input
    assert provider.last_truncated_documents  # and it says that it cut


# --------------------------------------------------------------------------
# what the operator is told


def test_backfill_report_names_every_cut_document():
    text = _embedding_backfill_report(
        mode="apply",
        status="complete",
        provider="ollama",
        model="bge-m3",
        pending=4,
        selected=4,
        estimated_tokens=90_000,
        estimated_cost_tokens=90_000,
        estimated_batches=1,
        embedded=4,
        skipped=[],
        failed=[],
        remaining=0,
        duration=1.0,
        consumed_tokens=90_000,
        truncated_inputs=3,
        dropped_tokens=41_230,
        input_bound_tokens=1024,
    )
    line = next(row for row in text.splitlines() if row.startswith("truncated_inputs:"))
    assert "3 document(s)" in line
    assert "1024-token input bound" in line
    assert "41230 tokens not embedded" in line
    assert "unchanged" in line


def test_backfill_report_stays_quiet_when_nothing_was_cut():
    text = _embedding_backfill_report(
        mode="apply",
        status="complete",
        provider="ollama",
        model="bge-m3",
        pending=1,
        selected=1,
        estimated_tokens=10,
        estimated_cost_tokens=10,
        estimated_batches=1,
        embedded=1,
        skipped=[],
        failed=[],
        remaining=0,
        duration=0.5,
        consumed_tokens=10,
    )
    assert "truncated_inputs" not in text


def test_truncation_counting_ignores_records_outside_the_current_batch():
    class Provider:
        last_truncated_documents = [
            type("R", (), {"index": 0, "tokens_before": 900, "tokens_after": 100})(),
            type("R", (), {"index": 5, "tokens_before": 900, "tokens_after": 100})(),
        ]

    assert _count_provider_truncations(Provider(), batch_size=1) == (1, 800)
    assert _count_provider_truncations(object(), batch_size=4) == (0, 0)
