"""Embedding provider abstractions for optional semantic retrieval.

Providers are deliberately independent from the engine.  In particular, model
downloads and dimension discovery happen only through the explicit warmup
command; resolving a provider never performs network or disk-heavy work.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Protocol, Sequence
from urllib.parse import urlsplit

from .ingest_policy import embedding_prefix_suffix
from .runtime_identity import _plugin_metadata, plugin_docs_url
from .config import companion_enable_command, DEFAULT_EMBEDDING_MAX_INPUT_TOKENS, effective_embedding_model, LCMConfig, embedding_provider_id, lcm_env_get, normalize_embedding_provider, profile_bound
from .tokens import count_tokens

logger = logging.getLogger(__name__)

_VOYAGE_URL = "https://api.voyageai.com/v1/embeddings"
# Contextualized-chunk models (voyage-context-*) live ONLY on this endpoint;
# posting them to the flat /v1/embeddings above returns HTTP 400 (live-proven on
# the real archive: zero rows written, clean lease behavior held).
_VOYAGE_CONTEXT_URL = "https://api.voyageai.com/v1/contextualizedembeddings"
_VOYAGE_RERANK_URL = "https://api.voyageai.com/v1/rerank"
# lcm_recall's cross-encoder rerank model. A lite model keeps the single extra
# API call cheap and inside the latency-sensitive recall deadline.
_VOYAGE_RERANK_MODEL = "rerank-2.5-lite"
_VOYAGE_MAX_BATCH_TOKENS = 80_000
_VOYAGE_MAX_DOCUMENT_TOKENS = 27_000
# Voyage caps a single request at 1000 input items regardless of token count;
# a batch bounded only by tokens can still exceed it (many short documents), so
# an item cap is enforced alongside the token budget.
_VOYAGE_MAX_BATCH_ITEMS = 1000
_VOYAGE_TOKEN_SAFETY_FACTOR = 0.9
_VOYAGE_BATCH_TOKEN_BUDGET = int(
    _VOYAGE_MAX_BATCH_TOKENS * _VOYAGE_TOKEN_SAFETY_FACTOR
)
_VOYAGE_DOCUMENT_TOKEN_BUDGET = int(
    _VOYAGE_MAX_DOCUMENT_TOKENS * _VOYAGE_TOKEN_SAFETY_FACTOR
)
# voyage-context-* /v1/contextualizedembeddings caps. Per the official docs
# (2026-07) a single request allows at most 1,000 inputs (inner lists), 120K
# total tokens across all inputs, and 16K total chunks across all inputs. The
# reference says of each document's inner list: "The total number of tokens
# in the list must not exceed 32,000 tokens."
# A document above the per-doc budget is split into contiguous sub-documents;
# a single chunk above the per-chunk cap is non-embeddable and skipped by the
# backfill path (chunking already caps a chunk well below 32K, so this is only
# a defensive guard).
_VOYAGE_CONTEXT_MAX_CHUNK_TOKENS = 32_000
_VOYAGE_CONTEXT_MAX_DOCUMENT_TOKENS = 32_000
_VOYAGE_CONTEXT_MAX_REQUEST_TOKENS = 120_000
_VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS = 16_000
_VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET = int(
    _VOYAGE_CONTEXT_MAX_DOCUMENT_TOKENS * _VOYAGE_TOKEN_SAFETY_FACTOR
)
_VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET = int(
    _VOYAGE_CONTEXT_MAX_REQUEST_TOKENS * _VOYAGE_TOKEN_SAFETY_FACTOR
)
_MAX_ATTEMPTS = 3
_RETRY_AFTER_BUDGET_S = 60.0
_FASTEMBED_THREADS = 2
_FASTEMBED_MODEL_LOCK = threading.RLock()
_FASTEMBED_MODELS: dict[tuple[str, str, int], Any] = {}
# Cached-only loads never wait for a download of the same key.
_FASTEMBED_BUILD_LOCKS: dict[tuple[tuple[str, str, int], bool], Any] = {}
_LOCAL_EMBED_MAX_WORKERS = 4
_LOCAL_EMBED_WORKER_SLOTS = threading.BoundedSemaphore(_LOCAL_EMBED_MAX_WORKERS)

BeforeDispatch = Callable[[tuple[int, ...]], None]

# --- client-side input bound for the HTTP embed routes ----------------------
# An HTTP embed route answers 400 to any input above its context window, and a
# refused input is an embedding that never lands. The route's window is NOT the
# model card's window: bge-m3 trains 8,192 positions but llmbox serves it
# through a 2,048-token embedder context, and the embed proxy is built to
# REFUSE rather than truncate (Ollama's default is a silent cut), while
# llama.cpp cannot extrapolate past n_ctx_train at all. So the only place a
# bound can live is here, before the payload is built, measured in
# `count_tokens` units -- which are the units the caller's corpus is counted in.
#
# The configured default and the measurement behind it live in
# config.DEFAULT_EMBEDDING_MAX_INPUT_TOKENS. When the route still refuses a
# bounded input the window halves and the same indexes are re-sent, down to this
# floor; the char/4 token estimate under-counts scripts like CJK by roughly 4x,
# so shrinking converges where a fixed cut would keep failing.
_EMBEDDING_INPUT_FLOOR_TOKENS = 128
_EMBEDDING_INPUT_SHRINK_RETRIES = 3
_EMBEDDING_INPUT_SHRINK_FACTOR = 0.5
# A cut snaps back to a word boundary only when that keeps this fraction of the
# window; below it the snap would discard more text than the cut itself did.
_EMBEDDING_INPUT_SNAP_FLOOR = 0.75
# Phrasings providers use to refuse an input for its size. Scanned for
# CLASSIFICATION ONLY: the matched text is never copied into an exception
# message, because a provider error body can echo the caller's documents and
# this plugin keeps document text out of logs and run reports (see
# _scrub_response_body). Mirrors summary_attempt._CONTEXT_LENGTH_ERROR_TOKENS.
_CONTEXT_LENGTH_REFUSAL_MARKERS = (
    "context length", "context window", "maximum context", "max context",
    "context limit", "too many tokens", "token limit",
    "maximum number of tokens", "prompt is too long", "input too long",
    "input is too long", "input length exceeds", "request too large",
    # llama.cpp's own wording for the same verdict (the shape this card was
    # filed on): "input (30000 tokens) is too large to process".
    "too large to process", "input is too large", "entity too large",
)

# Default model per provider for the raw-history CHUNK corpus. Voyage maps to
# voyage-context-4 (its contextualized-chunks model); local providers reuse the
# configured model unchanged (local-first posture, plain per-chunk embedding).
_DEFAULT_CHUNK_MODELS = {"voyage": "voyage-context-4"}


def default_chunk_model(provider: str, configured_model: str) -> str:
    """Return the chunk-corpus model for a provider.

    Voyage gets the contextualized voyage-context-4 default; every other
    provider reuses the configured summary model so the local-first posture is
    unchanged (fastembed/ollama chunk-embed with the same local model).
    """
    configured = str(configured_model or "").strip()
    key = str(provider or "").strip().lower()
    mapped = _DEFAULT_CHUNK_MODELS.get(embedding_provider_id(key))
    if mapped:
        # An explicit context model is the operator's stated chunk-model intent
        # and wins over the mapping; the voyage-context-4 default applies ONLY
        # when the configured model is a plain (non-context) voyage model. This
        # keeps the dry-run display equal to what apply resolves for the chunk
        # corpus (single resolution path through this function).
        if _is_voyage_context_model(configured):
            return configured
        return mapped
    return configured


def _is_voyage_context_model(model: str) -> bool:
    """True for Voyage contextualized-chunk models (voyage-context-3/-4/...).

    These are served ONLY by the ``/v1/contextualizedembeddings`` endpoint; the
    flat ``/v1/embeddings`` endpoint rejects them with HTTP 400.
    """
    return str(model or "").strip().lower().startswith("voyage-context")


def _plan_contextualized_requests(
    token_counts: "Sequence[Sequence[int]]",
    *,
    doc_token_budget: int,
    request_token_budget: int,
    request_chunk_budget: int,
    max_inputs: int,
) -> list[list[list[tuple[int, int]]]]:
    """Plan contextualized requests from per-document chunk token counts.

    ``token_counts[d]`` is the list of chunk token counts for document ``d``
    (oversize single chunks already removed by the caller). Any document whose
    summed tokens exceed ``doc_token_budget`` is split into contiguous
    sub-documents, each still an inputs inner-list (context is preserved within
    a sub-document). Sub-documents are then greedily packed into requests
    bounded by ``request_token_budget`` (total tokens), ``request_chunk_budget``
    (total chunks) and ``max_inputs`` (inner lists).

    Returns a list of requests; each request is a list of sub-documents; each
    sub-document is a list of ``(doc_index, chunk_index)`` positions, so the
    caller maps every planned chunk straight back to its source text/vector.
    """
    subdocs: list[list[tuple[int, int]]] = []
    for doc_index, tokens in enumerate(token_counts):
        current: list[tuple[int, int]] = []
        current_tokens = 0
        for chunk_index, tok in enumerate(tokens):
            if current and current_tokens + int(tok) > doc_token_budget:
                subdocs.append(current)
                current = []
                current_tokens = 0
            current.append((doc_index, chunk_index))
            current_tokens += int(tok)
        if current:
            subdocs.append(current)
    max_inputs = max(1, int(max_inputs))
    requests: list[list[list[tuple[int, int]]]] = []
    current_req: list[list[tuple[int, int]]] = []
    req_tokens = 0
    req_chunks = 0
    for sub in subdocs:
        sub_tokens = sum(int(token_counts[d][c]) for d, c in sub)
        sub_chunks = len(sub)
        if current_req and (
            req_tokens + sub_tokens > request_token_budget
            or req_chunks + sub_chunks > request_chunk_budget
            or len(current_req) + 1 > max_inputs
        ):
            requests.append(current_req)
            current_req = []
            req_tokens = 0
            req_chunks = 0
        current_req.append(sub)
        req_tokens += sub_tokens
        req_chunks += sub_chunks
    if current_req:
        requests.append(current_req)
    return requests


def embed_contextualized(
    provider: "EmbeddingProvider",
    chunks_by_doc: "Sequence[Sequence[str]]",
) -> list[list[list[float]]]:
    """Embed per-document chunk lists, contextualizing when the provider can.

    Returns one vector list per input document, aligned to that document's
    chunks. If the provider exposes ``embed_contextualized`` (Voyage), that is
    used; otherwise the chunks are flattened, embedded with the plain
    ``embed_documents`` path (ollama/fastembed local-first fallback), and
    regrouped by document so the return shape is identical either way.
    """
    method = getattr(provider, "embed_contextualized", None)
    if callable(method):
        return method(chunks_by_doc)
    flat: list[str] = []
    spans: list[tuple[int, int]] = []
    for chunks in chunks_by_doc:
        start = len(flat)
        flat.extend(str(chunk) for chunk in chunks)
        spans.append((start, len(flat)))
    vectors = provider.embed_documents(flat) if flat else []
    return [[list(vector) for vector in vectors[start:end]] for start, end in spans]


class EmbeddingProvider(Protocol):
    """Minimal provider contract consumed by later embedding workers."""

    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_document_batches(
        self,
        texts: Sequence[str],
        *,
        before_dispatch: BeforeDispatch | None = None,
    ) -> Iterator["EmbeddedDocumentBatch"]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingProviderError(RuntimeError):
    """Base class for operator-readable provider failures.

    HTTP paths attach ``status_code`` (and, for a 429 with ``Retry-After``,
    ``retry_after_s``) to the instance; the cloud catch-up bookkeeping reads
    both with ``getattr``. They stay instance attributes -- a class-level
    default would flip ``hasattr`` probes in the trace recorder and re-digest
    the backfill golden fixture -- so the declaration is typing-only.
    """

    if TYPE_CHECKING:
        status_code: int | None
        retry_after_s: float | None


class ProviderUnavailable(EmbeddingProviderError):
    """The configured provider or its optional dependency is unavailable."""


class ProviderNotWarmedUp(EmbeddingProviderError):
    """A local embedding model has not been explicitly downloaded yet."""


class ProviderCircuitOpen(EmbeddingProviderError):
    """Calls are temporarily blocked after repeated provider failures."""


class ProviderRateLimited(EmbeddingProviderError):
    """The local embedding call-rate guard is temporarily open."""


class ProviderPreDispatchError(EmbeddingProviderError):
    """Definitive outcome: durable marking ran, but provider I/O never started."""

    kind = "pre_dispatch"
    transport_started = False


class ProviderInputTooLarge(EmbeddingProviderError):
    """Definitive outcome: the route refused an input for its size.

    A property of the input, not of the route's health (the same reading
    ``summary_attempt.is_summary_context_length_error`` gives a summary call),
    so this class is kept out of the availability breaker: a run of oversized
    summaries must not blackhole recall queries. The message is synthetic --
    provider error text can echo the caller's documents, so it is never copied
    into the failure an operator sees.
    """

    kind = "input_too_large"

    def __init__(self, message: str, *, status: int) -> None:
        super().__init__(message)
        self.status = status
        self.status_code = status


@dataclass(frozen=True)
class InputTruncation:
    """One input the client cut to fit the route before dispatching it."""

    index: int
    tokens_before: int
    tokens_after: int
    window_tokens: int


class VoyageError(EmbeddingProviderError):
    """A classified Voyage API failure."""

    def __init__(self, kind: str, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code


class VoyageChunkRejectionBudgetExhausted(VoyageError):
    """The last 400 and the indexes of the unsent pieces in its retry tree."""

    def __init__(self, rejection: VoyageError, pending_indexes: tuple[int, ...]):
        super().__init__(rejection.kind, str(rejection), status_code=rejection.status_code)
        self.pending_indexes = pending_indexes


class ChunkDispatchCallbacks:
    """A dispatch hook that can also settle a definitive rejection."""

    def __init__(
        self,
        before_dispatch: BeforeDispatch,
        after_rejection: Callable[[VoyageError, bool], None],
    ) -> None:
        self.before_dispatch = before_dispatch
        self.after_rejection = after_rejection

    def __call__(self, indexes: tuple[int, ...]) -> None:
        self.before_dispatch(indexes)


@dataclass(frozen=True)
class HttpResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes


HttpTransport = Callable[..., HttpResponse]


@dataclass(frozen=True)
class EmbeddedDocumentBatch:
    """One provider-accepted request, preserving original document indexes."""

    indexes: tuple[int, ...]
    vectors: tuple[tuple[float, ...], ...]


def _drain_local_embedding_workers(deadline: float) -> bool:
    """Wait for occupied encoder slots within the caller's shared exit deadline."""
    slots = _LOCAL_EMBED_WORKER_SLOTS
    acquired = 0
    try:
        for _ in range(_LOCAL_EMBED_MAX_WORKERS):
            if not slots.acquire(timeout=max(0.0, deadline - time.monotonic())):
                return False
            acquired += 1
        return True
    finally:
        for _ in range(acquired):
            slots.release()


def _run_blocking_with_deadline(
    call: Callable[[], Any], *, timeout: float, provider: str
) -> Any:
    """Bound a local blocking encoder without waiting for an overrun worker."""
    budget = max(0.0, float(timeout))
    if budget <= 0:
        raise EmbeddingProviderError(f"{provider} operation deadline exceeded")
    deadline = time.monotonic() + budget
    worker_slots = _LOCAL_EMBED_WORKER_SLOTS
    if not worker_slots.acquire(timeout=budget):
        raise EmbeddingProviderError(f"{provider} worker capacity exhausted")
    result: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            result.put((True, call()))
        except BaseException as exc:  # propagated in the caller thread
            result.put((False, exc))
        finally:
            # A timed-out caller deliberately leaves the slot held until its
            # daemon worker really exits. Repeated timeouts therefore cannot
            # accumulate an unbounded number of live local encoders.
            worker_slots.release()

    worker = threading.Thread(
        target=profile_bound(run), name=f"lcm-{provider.lower()}-embedding", daemon=True
    )
    try:
        worker.start()
    except BaseException:
        worker_slots.release()
        raise
    worker.join(max(0.0, deadline - time.monotonic()))
    if worker.is_alive():
        raise EmbeddingProviderError(f"{provider} operation deadline exceeded")
    ok, value = result.get_nowait()
    if not ok:
        raise value
    return value


def _is_loopback_url(url: str) -> bool:
    try:
        host = urlsplit(url).hostname or ""
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# Providers that embed on this machine and never transmit text off-box. The raw-
# text consent gate on the chunk corpus is waived for these (F1).
_LOCAL_EMBEDDING_PROVIDERS = frozenset({"fastembed", "ollama"})


def _is_local_embedding_provider(provider_name: str) -> bool:
    return str(provider_name or "").strip().lower() in _LOCAL_EMBEDDING_PROVIDERS


def _automatic_chunks_allowed(config: Any, *, include_cloud: bool = False) -> bool:
    provider = str(getattr(config, "embedding_provider", "") or "").strip().lower()
    provider = embedding_provider_id(provider)
    if not _is_local_embedding_provider(provider):
        return include_cloud
    if provider != "ollama":
        return True  # FastEmbed runs in this process
    # Read the base URL exactly as resolve_provider/OllamaProvider do.
    base_url = str(
        getattr(config, "ollama_base_url", "http://127.0.0.1:11434")
    ).strip().rstrip("/") or "http://127.0.0.1:11434"
    return _is_loopback_url(base_url)


def _default_http_transport(
    *,
    url: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> HttpResponse:
    """POST JSON using urllib while preserving HTTP error response bodies."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=dict(headers),
        method="POST",
    )
    try:
        open_request = urllib.request.urlopen
        if _is_loopback_url(url):
            open_request = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        with open_request(request, timeout=timeout) as response:
            return HttpResponse(
                status=int(response.status),
                headers=dict(response.headers.items()),
                body=response.read(),
            )
    except urllib.error.HTTPError as exc:
        return HttpResponse(
            status=int(exc.code),
            headers=dict(exc.headers.items()) if exc.headers else {},
            body=exc.read(),
        )


@dataclass
class EmbeddingCircuitBreaker:
    """Small process-local circuit breaker, separate from summarization."""

    failure_threshold: int = 2
    cooldown_seconds: float = 300.0
    _failures: int = 0
    _open_until: float = 0.0

    def allows(self, *, now: float | None = None) -> bool:
        current = time.monotonic() if now is None else now
        if self._open_until and current >= self._open_until:
            self._open_until = 0.0
            self._failures = 0
        return current >= self._open_until

    def is_open(self, *, now: float | None = None) -> bool:
        """Read-only peek: never resets state another thread may have just set."""
        open_until = self._open_until
        current = time.monotonic() if now is None else now
        return bool(open_until) and current < open_until

    def record_success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def record_failure(self, *, now: float | None = None) -> None:
        self._failures += 1
        if self._failures >= max(1, int(self.failure_threshold or 1)):
            current = time.monotonic() if now is None else now
            self._open_until = current + max(0.0, float(self.cooldown_seconds or 0.0))


@dataclass
class EmbeddingSpendGuard:
    """Sliding-window call guard that bounds accidental embedding spend."""

    max_calls: int = 60
    window_seconds: float = 60.0
    backoff_seconds: float = 60.0
    _calls: list[float] = field(default_factory=list)
    _backoff_until: float = 0.0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self._calls = [called_at for called_at in self._calls if called_at >= cutoff]

    def allows(self, *, now: float | None = None) -> bool:
        if self.max_calls <= 0:
            return True
        current = time.monotonic() if now is None else now
        if current < self._backoff_until:
            return False
        self._prune(current)
        return len(self._calls) < self.max_calls

    def record_call(self, *, now: float | None = None) -> None:
        if self.max_calls <= 0:
            return
        current = time.monotonic() if now is None else now
        self._prune(current)
        self._calls.append(current)
        if len(self._calls) >= self.max_calls:
            self._calls.clear()
            self._backoff_until = current + max(0.0, self.backoff_seconds)

    def clear(self) -> None:
        self._calls.clear()
        self._backoff_until = 0.0


class _ResilientProvider:
    provider_id = "unknown"

    def __init__(
        self,
        *,
        breaker: EmbeddingCircuitBreaker | None = None,
        spend_guard: EmbeddingSpendGuard | None = None,
    ) -> None:
        self.breaker = breaker or EmbeddingCircuitBreaker()
        self.spend_guard = spend_guard or EmbeddingSpendGuard()

    def _guarded(self, call: Callable[[], Any]) -> Any:
        if not self.breaker.allows():
            raise ProviderCircuitOpen(
                f"{self.provider_id} embedding circuit is cooling down"
            )
        if not self.spend_guard.allows():
            raise ProviderRateLimited(
                f"{self.provider_id} embedding call-rate guard is cooling down"
            )
        self.spend_guard.record_call()
        try:
            result = call()
        except Exception as exc:
            # Authentication failures are definitive operator/configuration
            # errors, not evidence that the provider is temporarily
            # unavailable. Keeping them out of the breaker preserves the
            # actionable VoyageError on every attempt instead of eventually
            # replacing it with a misleading cooling-down error.
            if not (isinstance(exc, VoyageError) and exc.kind == "auth") and not isinstance(
                exc, ProviderInputTooLarge
            ):
                # A size refusal is the client sending too much, not the route
                # being unhealthy: recording it would trip the breaker on a
                # large backfill and replace every recall query with a
                # cooling-down error.
                self.breaker.record_failure()
            raise
        # A caller handling a definitive rejection can return the error as
        # data. Preserve the breaker state until a request actually succeeds
        # or raises a failure.
        if not isinstance(result, EmbeddingProviderError):
            self.breaker.record_success()
        return result


def _cut_to_token_budget(text: str, budget_tokens: int) -> tuple[str, int, int]:
    """Return ``(text, tokens_before, tokens_after)`` for one embeddable input.

    ``text`` comes back unchanged when it already fits ``budget_tokens`` as
    ``hermes_lcm.tokens.count_tokens`` counts them -- the same counter the
    corpus is counted in, so the bound is expressed in units the caller can
    reason about. The cut is estimated by proportion (the client count is itself
    a char ratio, so the first guess is close), walked back until the count
    actually fits, then snapped back to the last word boundary that keeps most
    of the window so a bound does not sever a word for nothing.
    """
    tokens_before = count_tokens(text)
    if budget_tokens <= 0 or tokens_before <= 0 or tokens_before <= budget_tokens:
        return text, tokens_before, tokens_before
    cut = max(1, int(len(text) * budget_tokens / tokens_before))
    # The walk, not the ratio, is what guarantees the budget: a real tokenizer
    # can disagree with the char estimate in either direction.
    for _ in range(32):
        if count_tokens(text[:cut]) <= budget_tokens:
            break
        cut = max(1, int(cut * _EMBEDDING_INPUT_SHRINK_FACTOR))
    boundary = max(text.rfind(" ", 0, cut + 1), text.rfind("\n", 0, cut + 1))
    if boundary >= max(1, int(cut * _EMBEDDING_INPUT_SNAP_FLOOR)):
        cut = boundary
    bounded = text[:cut]
    return bounded, tokens_before, count_tokens(bounded)


def _refuses_input_size(body: bytes, *, status: int) -> bool:
    """True when a provider error body refuses the input for its size.

    Read for CLASSIFICATION only: nothing from the body is returned, raised or
    logged, because a provider error can echo the caller's documents.

    A 429 never classifies as a size refusal, whatever its body says: rate
    responses routinely mention tokens ("Too many tokens per minute" matches
    the too-many-tokens marker), and misclassifying one would bypass the
    availability breaker and burn the window-shrink resends on a retryable
    verdict. 5xx stays classifiable because llama.cpp answers a genuine size
    refusal ("input (30000 tokens) is too large to process") with a 500.
    """
    if status == 429:
        return False
    if isinstance(body, (bytes, bytearray)):
        decoded = bytes(body).decode("utf-8", "replace")
    else:  # pragma: no cover - defensive against a transport that returns text
        decoded = str(body or "")
    normalized = " ".join(
        decoded[:4096].replace("-", " ").replace("_", " ").lower().split()
    )
    return any(marker in normalized for marker in _CONTEXT_LENGTH_REFUSAL_MARKERS)


class InputWindowBound:
    """Bounds one HTTP route's embed inputs and learns that route's real window.

    The configured budget estimates a property of the DEPLOYMENT (the server's
    context setting and its tokenizer), not of the model, so it is allowed to be
    wrong: when the route refuses an input the client already bounded, the window
    halves and stays halved for the life of the provider. That converges for any
    script ratio, where a fixed cut would keep failing the same documents.
    """

    def __init__(self, *, provider: str, max_tokens: int) -> None:
        self.provider = provider
        self.limit_tokens = max(0, int(max_tokens))
        self.window_tokens = self.limit_tokens
        self.truncated: list[InputTruncation] = []

    @property
    def enabled(self) -> bool:
        return self.limit_tokens > 0

    def reset(self) -> None:
        """Forget the previous call's truncations: one report per provider call."""
        self.truncated = []

    def apply(
        self,
        texts: Sequence[str],
        *,
        indexes: Sequence[int] | None = None,
        record: bool = True,
    ) -> list[str]:
        """Bound every input, recording cuts under the caller's own indexes."""
        if not self.enabled:
            return [str(text) for text in texts]
        window = self.window_tokens
        bounded: list[str] = []
        for position, raw in enumerate(texts):
            text = str(raw)
            cut, before, after = _cut_to_token_budget(text, window)
            if len(cut) != len(text):
                index = position if indexes is None else int(indexes[position])
                if record:
                    self.truncated.append(InputTruncation(
                        index=index,
                        tokens_before=before,
                        tokens_after=after,
                        window_tokens=window,
                    ))
                logger.warning(
                    "%s embedding input index=%d is %d tokens; sent %d of it "
                    "(window=%d; LCM_EMBEDDING_MAX_INPUT_TOKENS)",
                    self.provider, index, before, after, window,
                )
            bounded.append(cut)
        return bounded

    def bound_text(self, text: str) -> str:
        """Bound one standalone input (a query). Logged, not recorded."""
        if not self.enabled:
            return text
        text = str(text)
        cut, before, after = _cut_to_token_budget(text, self.window_tokens)
        if len(cut) != len(text):
            logger.info(
                "%s embedding query cut from %d to %d tokens (window=%d)",
                self.provider, before, after, self.window_tokens,
            )
        return cut

    def shrink(self) -> int:
        """Halve the window after a size refusal; 0 once the floor is reached."""
        if not self.enabled:
            return 0
        floor = min(_EMBEDDING_INPUT_FLOOR_TOKENS, self.window_tokens)
        candidate = max(floor, int(self.window_tokens * _EMBEDDING_INPUT_SHRINK_FACTOR))
        if candidate >= self.window_tokens:
            return 0
        previous = self.window_tokens
        self.window_tokens = candidate
        logger.warning(
            "%s embedding route refused a %d-token input; the client input "
            "window is %d tokens for this process",
            self.provider, previous, candidate,
        )
        return candidate


class _InputBoundedProvider:
    """Input bounding shared by the two HTTP embed providers.

    Both put several documents in one request, so one oversized summary used to
    fail the whole request and lose every vector in it. Every input is bounded
    before the payload is built, and a size refusal re-sends the same indexes
    under a halved window before the operator is told anything went wrong.
    """

    # Provided by the concrete HTTP providers; declared here so the shared
    # helpers type-check against the mixin on its own.
    provider_id = "unknown"

    def _embed(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        raise NotImplementedError("_InputBoundedProvider requires an HTTP provider")

    def _http_failure(
        self, response: HttpResponse, *, provider: str
    ) -> EmbeddingProviderError:
        """Build the error for a non-2xx embed response.

        A size refusal gets its own class so maintenance reports can name it and
        the availability breaker can ignore it. Only the classification reads the
        body: the returned message is synthetic because a provider error body can
        echo the caller's documents.

        Every failure carries ``status_code``, and a 429 with ``Retry-After``
        carries ``retry_after_s``: the cloud catch-up bookkeeping in command.py
        reads both attributes to decide definitive rejections and backoff, on
        every provider path, so they are attached here once rather than at
        each raise site.
        """
        if _refuses_input_size(response.body, status=response.status):
            error: EmbeddingProviderError = ProviderInputTooLarge(
                f"{provider} embedding request refused: the input exceeds the "
                f"provider context window (HTTP {response.status}). Inputs are "
                f"bounded to LCM_EMBEDDING_MAX_INPUT_TOKENS; this route accepts "
                f"less, so lower it.",
                status=response.status,
            )
        else:
            error = EmbeddingProviderError(
                f"{provider} embedding request failed ({response.status})"
            )
        error.status_code = response.status
        if response.status == 429 and (
            retry_after := _header(response.headers, "Retry-After")
        ) is not None:
            error.retry_after_s = _retry_after_seconds(retry_after)
        return error

    def _init_input_bound(self, config: LCMConfig | None) -> None:
        raw = getattr(config, "embedding_max_input_tokens", None)
        if raw is None:
            raw = DEFAULT_EMBEDDING_MAX_INPUT_TOKENS
        try:
            max_tokens = int(raw)
        except (TypeError, ValueError):
            max_tokens = DEFAULT_EMBEDDING_MAX_INPUT_TOKENS
        self._input_bound = InputWindowBound(
            provider=self.provider_id, max_tokens=max_tokens
        )

    def _input(self) -> InputWindowBound:
        """The provider's bound, built lazily so subclass shims stay safe."""
        bound = getattr(self, "_input_bound", None)
        if bound is None:
            bound = InputWindowBound(
                provider=self.provider_id,
                max_tokens=DEFAULT_EMBEDDING_MAX_INPUT_TOKENS,
            )
            self._input_bound = bound
        return bound

    @property
    def last_truncated_documents(self) -> list[InputTruncation]:
        """Which inputs the most recent document call cut to fit the route."""
        return list(self._input().truncated)

    @property
    def input_token_limit(self) -> int:
        """The configured input bound in count_tokens units (0 = send whole)."""
        return self._input().limit_tokens

    def _bound_inputs(
        self, texts: Sequence[str], *, indexes: Sequence[int] | None = None
    ) -> list[str]:
        return self._input().apply(texts, indexes=indexes)

    def _embed_bounded_documents(
        self,
        texts: Sequence[str],
        *,
        deadline_budget_s: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        """Embed bounded documents, halving the window if the route refuses."""
        deadline = time.monotonic() + max(float(deadline_budget_s or 0.0), 0.0)
        attempts = 0
        while True:
            try:
                return self._embed(
                    texts,
                    deadline_budget_s=deadline_budget_s,
                    max_attempts=max_attempts,
                    before_transport=before_transport,
                )
            except ProviderInputTooLarge:
                remaining = deadline - time.monotonic()
                window = (
                    self._input().shrink()
                    if attempts < _EMBEDDING_INPUT_SHRINK_RETRIES
                    else 0
                )
                if window <= 0 or remaining <= 0.0:
                    raise
                attempts += 1
                # The indexes are already durably dispatched under the previous
                # request id and the route refused without accepting anything,
                # so the retry re-sends them without marking dispatch twice.
                texts = self._input().apply(texts, record=False)
                before_transport = None
                deadline_budget_s = remaining


def _response_json(response: HttpResponse, *, provider: str) -> dict[str, Any]:
    try:
        decoded = json.loads(response.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EmbeddingProviderError(
            f"{provider} returned an invalid JSON response"
        ) from exc
    if not isinstance(decoded, dict):
        raise EmbeddingProviderError(f"{provider} returned an invalid response shape")
    return decoded


def _coerce_vectors(raw: Any, *, provider: str) -> list[list[float]]:
    if not isinstance(raw, list):
        raise EmbeddingProviderError(f"{provider} response did not contain embeddings")
    vectors: list[list[float]] = []
    for vector in raw:
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        if not isinstance(vector, (list, tuple)):
            raise EmbeddingProviderError(f"{provider} returned an invalid embedding")
        try:
            vectors.append([float(value) for value in vector])
        except (TypeError, ValueError) as exc:
            raise EmbeddingProviderError(
                f"{provider} returned a non-numeric embedding"
            ) from exc
    return vectors


def _scrub_response_body(body: bytes) -> str:
    """Keep useful API errors while removing fields likely to echo inputs."""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "<unparseable response body suppressed>"

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                str(key): (
                    "[REDACTED]"
                    if any(
                        marker in str(key).strip().lower()
                        for marker in ("input", "texts", "documents")
                    )
                    else scrub(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            return "[REDACTED]"
        return value

    return json.dumps(scrub(payload), ensure_ascii=True, sort_keys=True)


def _header(headers: Mapping[str, str], name: str) -> str | None:
    wanted = name.lower()
    for key, value in headers.items():
        if str(key).lower() == wanted:
            return str(value)
    return None


def _retry_after_seconds(value: str | None, *, now: float | None = None) -> float:
    if not value:
        return 0.0
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            current = time.time() if now is None else now
            return max(0.0, parsed.timestamp() - current)
        except (TypeError, ValueError, OverflowError):
            return 0.0


class VoyageProvider(_ResilientProvider):
    provider_id = "voyage"

    def __init__(
        self,
        model: str,
        *,
        transport: HttpTransport | None = None,
        timeout: float = 3.0,
        sleeper: Callable[[float], None] = time.sleep,
        breaker: EmbeddingCircuitBreaker | None = None,
        spend_guard: EmbeddingSpendGuard | None = None,
        max_batch_items: int = _VOYAGE_MAX_BATCH_ITEMS,
    ) -> None:
        super().__init__(breaker=breaker, spend_guard=spend_guard)
        self._model_id = str(model).strip()
        if not self._model_id:
            raise ValueError("Voyage embedding model must not be empty")
        # Context models are dispatched through the contextualized endpoint; the
        # flat _request payload path is guarded against them (see _request).
        self._is_context = _is_voyage_context_model(self._model_id)
        # Populated from every successful response's usage.total_tokens so a
        # caller can report provider-billed document and query tokens.
        self.last_usage_tokens = 0
        self._transport = transport or _default_http_transport
        self.timeout = float(timeout)
        self._sleep = sleeper
        self._dim = 0
        # Voyage rejects any request above 1,000 input items; that hard limit is
        # authoritative regardless of config, so clamp down to it. A config value
        # above the cap (e.g. 2000) would otherwise emit a >1000-input request.
        self.max_batch_items = max(1, min(int(max_batch_items), _VOYAGE_MAX_BATCH_ITEMS))
        self.last_skipped_documents: list[int] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _error(
        self, response: HttpResponse, *, include_body: bool = True
    ) -> VoyageError:
        status = response.status
        if status in {401, 403}:
            kind = "auth"
        elif status == 429:
            kind = "rate_limit"
        elif 400 <= status < 500:
            kind = "bad_request"
        else:
            kind = "server_error"
        scrubbed = (
            _scrub_response_body(response.body)
            if include_body
            else "[SKIPPED: response-processing deadline]"
        )
        logger.warning("Voyage embedding error status=%s body=%s", status, scrubbed)
        error = VoyageError(kind, f"Voyage embedding request failed ({status})", status_code=status)
        if status == 429 and (retry_after := _header(response.headers, "Retry-After")) is not None:
            error.retry_after_s = _retry_after_seconds(retry_after)
        return error

    def _request(
        self,
        texts: Sequence[str],
        *,
        input_type: str,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        retry_after_budget_s: float = _RETRY_AFTER_BUDGET_S,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
        url: str = _VOYAGE_URL,
        payload: Mapping[str, Any] | None = None,
        parse: Callable[[HttpResponse], Any] | None = None,
    ) -> Any:
        """POST to Voyage under one absolute deadline across attempts + backoff.

        ``payload``/``parse``/``url`` are injected by the contextualized path
        (:meth:`_contextualized_request`); when omitted this builds and parses
        the flat ``/v1/embeddings`` request unchanged and returns
        ``list[list[float]]`` ordered to ``texts``.
        """
        api_key = lcm_env_get("VOYAGE_API_KEY", "").strip()
        if not api_key:
            raise VoyageError("auth", "VOYAGE_API_KEY is not set")
        if payload is None:
            # Guard: a context model must NEVER be posted to the flat endpoint
            # (live-proven HTTP 400). Callers route context models through the
            # contextualized endpoint, which injects its own payload/url below.
            if self._is_context:
                raise VoyageError(
                    "bad_request",
                    f"{self.model_id} is a contextualized model; use the "
                    "contextualized endpoint",
                )
            payload = {
                "model": self.model_id,
                "input": list(texts),
                "input_type": input_type,
                "truncation": False,
            }
        request_timeout = self.timeout if timeout is None else max(0.001, float(timeout))
        attempts = max(1, int(max_attempts))
        retry_after_spent = 0.0
        last_error: VoyageError | None = None
        # ONE monotonic deadline across every attempt AND its backoff sleep, so
        # a tiny budget returns in ~that budget rather than accumulating
        # per-attempt timeouts plus exponential backoff.
        deadline = (
            time.monotonic() + max(0.0, float(deadline_budget_s))
            if deadline_budget_s is not None
            else None
        )

        def _remaining() -> float | None:
            return None if deadline is None else deadline - time.monotonic()

        for attempt in range(attempts):
            remaining = _remaining()
            if remaining is not None:
                if remaining <= 0:
                    raise last_error or VoyageError(
                        "timeout", "Voyage operation deadline exceeded"
                    )
            if before_transport is not None:
                before_transport()
            # The durable callback is intentionally the final preflight. It may
            # block on SQLite, so recompute the budget AFTER it returns and do
            # not begin billable transport with a stale timeout.
            remaining = _remaining()
            if remaining is not None:
                if remaining <= 0:
                    raise ProviderPreDispatchError(
                        "Voyage operation deadline exceeded before transport"
                    )
                attempt_timeout = min(request_timeout, remaining)
            else:
                attempt_timeout = request_timeout
            try:
                response = self._transport(
                    url=url,
                    payload=payload,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=attempt_timeout,
                )
            except (OSError, TimeoutError, urllib.error.URLError) as exc:
                last_error = VoyageError("network", f"Voyage network error: {exc}")
                # Once transport starts, a timeout/network exception cannot
                # prove the remote rejected the request. Never automatically
                # resend an identical potentially-billable operation.
                raise last_error from exc

            if 200 <= response.status < 300:
                # Transport completion does not stop the operation clock. A
                # large/malicious response can make JSON decode, sorting, and
                # vector coercion block, so keep the complete success parser
                # inside the same absolute budget and do not publish a result
                # that only became available after expiry.
                remaining = _remaining()
                if remaining is not None and remaining <= 0:
                    raise VoyageError(
                        "timeout",
                        "Voyage operation deadline exceeded before response processing",
                    )

                def parse_success() -> list[list[float]]:
                    data = _response_json(response, provider="Voyage")
                    rows = data.get("data")
                    if not isinstance(rows, list):
                        raise EmbeddingProviderError(
                            "Voyage response did not contain embedding data"
                        )
                    ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
                    parsed = _coerce_vectors(
                        [
                            row.get("embedding")
                            for row in ordered
                            if isinstance(row, dict)
                        ],
                        provider="Voyage",
                    )
                    if len(parsed) != len(texts):
                        raise EmbeddingProviderError(
                            "Voyage returned a different number of embeddings than requested"
                        )
                    usage = data.get("usage")
                    if isinstance(usage, dict):
                        try:
                            self.last_usage_tokens = int(usage.get("total_tokens", 0))
                        except (TypeError, ValueError):
                            pass
                    return parsed

                runner = (
                    (lambda: parse(response)) if parse is not None else parse_success
                )
                try:
                    vectors = (
                        runner()
                        if remaining is None
                        else _run_blocking_with_deadline(
                            runner,
                            timeout=remaining,
                            provider="Voyage response processing",
                        )
                    )
                except EmbeddingProviderError as exc:
                    if deadline is not None and _remaining() <= 0:
                        raise VoyageError(
                            "timeout",
                            "Voyage operation deadline exceeded during response processing",
                        ) from exc
                    raise
                if deadline is not None and _remaining() <= 0:
                    raise VoyageError(
                        "timeout",
                        "Voyage operation deadline exceeded during response processing",
                    )
                return vectors

            remaining = _remaining()
            if remaining is not None and remaining <= 0:
                raise self._error(response, include_body=False)
            if remaining is None:
                last_error = self._error(response)
            else:
                try:
                    last_error = _run_blocking_with_deadline(
                        lambda: self._error(response),
                        timeout=remaining,
                        provider="Voyage error response processing",
                    )
                except EmbeddingProviderError:
                    # The status code itself is already authoritative even if
                    # diagnostic body scrubbing cannot finish in-budget. Do
                    # not wait for it, and never turn a 5xx into an auto-retry.
                    last_error = self._error(response, include_body=False)
            if deadline is not None and _remaining() <= 0:
                raise self._error(response, include_body=False)
            # A 429 is an authoritative rejection and is safe to retry. A 5xx
            # may follow remote acceptance, so it is deliberately fail-closed.
            retryable = response.status == 429
            if not retryable or attempt + 1 >= attempts:
                raise last_error
            if response.status == 429:
                delay = _retry_after_seconds(_header(response.headers, "Retry-After"))
                remaining_retry_after = retry_after_budget_s - retry_after_spent
                if delay > remaining_retry_after:
                    raise last_error
                retry_after_spent += delay
            else:
                delay = min(25.0, 0.5 * (2 ** attempt))
            if not self._sleep_within_deadline(delay, deadline):
                raise last_error
        raise last_error or VoyageError("network", "Voyage request failed")

    def _parse_contextualized(
        self, response: HttpResponse, *, expected: Sequence[int]
    ) -> list[list[list[float]]]:
        """Parse the nested contextualized response, order-preserving.

        The response ``data`` is one object per input list (outer ``index``),
        each nesting its own ``data`` list of ``{embedding, index, ...}`` chunk
        objects. Both levels are sorted by ``index`` so a KNN hit maps straight
        back to its ``(document, chunk)`` position regardless of wire order.
        ``usage.total_tokens`` is recorded for provider-billed accounting.
        """
        data = _response_json(response, provider="Voyage")
        rows = data.get("data")
        if not isinstance(rows, list):
            raise EmbeddingProviderError(
                "Voyage contextualized response did not contain embedding data"
            )
        ordered_outer = sorted(
            (row for row in rows if isinstance(row, dict)),
            key=lambda row: int(row.get("index", 0)),
        )
        if len(ordered_outer) != len(expected):
            raise EmbeddingProviderError(
                "Voyage returned a different number of documents than requested"
            )
        result: list[list[list[float]]] = []
        for outer, want in zip(ordered_outer, expected):
            inner = outer.get("data")
            if not isinstance(inner, list):
                raise EmbeddingProviderError(
                    "Voyage contextualized document did not contain embeddings"
                )
            ordered_inner = sorted(
                (item for item in inner if isinstance(item, dict)),
                key=lambda item: int(item.get("index", 0)),
            )
            vectors = _coerce_vectors(
                [item.get("embedding") for item in ordered_inner], provider="Voyage"
            )
            if len(vectors) != want:
                raise EmbeddingProviderError(
                    "Voyage returned a different number of chunk embeddings than requested"
                )
            result.append(vectors)
        usage = data.get("usage")
        if isinstance(usage, dict):
            try:
                self.last_usage_tokens = int(usage.get("total_tokens", 0))
            except (TypeError, ValueError):
                pass
        return result

    def _contextualized_request(
        self,
        inputs: Sequence[Sequence[str]],
        *,
        input_type: str,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        retry_after_budget_s: float = _RETRY_AFTER_BUDGET_S,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[list[float]]]:
        """POST one contextualized request; returns per-document vector lists.

        Reuses the flat path's retry/deadline/cap discipline (:meth:`_request`)
        with an injected ``inputs`` payload and nested parser, so a context
        model shares the same absolute-deadline and fail-closed semantics.
        """
        groups = [[str(chunk) for chunk in group] for group in inputs]
        expected = [len(group) for group in groups]
        payload = {
            "model": self.model_id,
            "inputs": groups,
            "input_type": input_type,
        }
        return self._request(
            (),
            input_type=input_type,
            timeout=timeout,
            max_attempts=max_attempts,
            retry_after_budget_s=retry_after_budget_s,
            deadline_budget_s=deadline_budget_s,
            before_transport=before_transport,
            url=_VOYAGE_CONTEXT_URL,
            payload=payload,
            parse=lambda response: self._parse_contextualized(
                response, expected=expected
            ),
        )

    def _embed_document_request(
        self, texts: Sequence[str], **kwargs: Any
    ) -> list[list[float]]:
        """Embed a batch of documents, routing context models correctly.

        Non-context models keep the flat endpoint unchanged. Context models go
        through the contextualized endpoint as one single-chunk input list per
        document (each document = one inner list; true cross-chunk grouping is
        available via :meth:`embed_contextualized`), so the flat 400 is avoided
        while the batch contract (one vector per input document) is preserved.
        """
        if not self._is_context:
            return self._request(texts, input_type="document", **kwargs)
        nested = self._contextualized_request(
            [[text] for text in texts], input_type="document", **kwargs
        )
        return [group[0] for group in nested]

    def embed_contextualized(
        self, chunks_by_doc: Sequence[Sequence[str]]
    ) -> list[list[list[float]]]:
        """Embed per-document chunk lists via the contextualized endpoint.

        One inner list per source document (conversation/message group); the
        return nests one vector per chunk, aligned to each document's chunks.
        Non-context Voyage models have no contextualized endpoint, so they fall
        back to a flat per-chunk embedding regrouped by document — the module
        ``embed_contextualized`` helper handles that dispatch for local
        providers; here (Voyage) a context model uses the real endpoint.
        """
        groups = [[str(chunk) for chunk in group] for group in chunks_by_doc]
        if not groups:
            return []
        if not self._is_context:
            # A non-context voyage model: embed the flattened chunks and regroup.
            flat = [chunk for group in groups for chunk in group]
            vectors = self.embed_documents(flat) if flat else []
            result: list[list[list[float]]] = []
            offset = 0
            for group in groups:
                result.append(
                    [list(vector) for vector in vectors[offset:offset + len(group)]]
                )
                offset += len(group)
            return result
        # A context model: split oversize documents and pack the resulting
        # sub-documents into cap-respecting requests, reassembling each chunk's
        # vector back into its source document/chunk position.
        token_counts = [[count_tokens(chunk) for chunk in group] for group in groups]
        plan = _plan_contextualized_requests(
            token_counts,
            doc_token_budget=_VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET,
            request_token_budget=_VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET,
            request_chunk_budget=_VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS,
            max_inputs=self.max_batch_items,
        )
        result: list[list[list[float]]] = [[[] for _ in group] for group in groups]
        for request in plan:
            inputs = [[groups[d][c] for d, c in sub] for sub in request]
            nested = self._guarded(
                lambda inputs=inputs: self._contextualized_request(
                    inputs, input_type="document", deadline_budget_s=self.timeout
                )
            )
            for sub, sub_vectors in zip(request, nested):
                for (d, c), vector in zip(sub, sub_vectors):
                    result[d][c] = list(vector)
        return result

    @property
    def supports_contextualized_grouping(self) -> bool:
        """True when this model can contextualize a document's chunks together.

        Only voyage-context-* models actually gain cross-chunk context; a plain
        voyage model keeps the flat per-chunk backfill path unchanged.
        """
        return self._is_context

    def embed_chunk_group_batches(
        self,
        groups: Sequence[Sequence[tuple[int, str]]],
        *,
        before_dispatch: BeforeDispatch | None = None,
    ) -> Iterator[EmbeddedDocumentBatch]:
        """Contextualized chunk embedding, grouped one document per message.

        Each group is one document — a message's chunks — as ``(flat_index,
        text)`` pairs, where ``flat_index`` is the chunk's position in the
        caller's flat backfill batch. A document's chunks are sent together in
        one inputs inner-list so voyage-context-* contextualizes them across the
        message, then each yielded :class:`EmbeddedDocumentBatch` still carries
        per-chunk flat indexes + vectors so the caller publishes every chunk as
        its own independent row. Each request, including a smaller request
        after a definitive rejection, gets its own dispatch hook call.

        Documents above the 28,800-token budget are split into contiguous
        sub-documents to respect the 32,000-token limit per inner list. A
        single chunk above the per-chunk cap is recorded in
        ``last_skipped_documents`` and never dispatched. Requests have separate
        120K-token / 16K-chunk / 1,000-input caps.
        """
        deadline = time.monotonic() + max(0.0, self.timeout)
        self.last_skipped_documents = []

        def _remaining() -> float:
            return deadline - time.monotonic()

        # Tokenize and drop oversize single chunks (defensive; chunking caps a
        # chunk well below the per-chunk limit). Surviving chunks keep their
        # (flat_index, text) identity and per-document grouping.
        documents: list[list[tuple[int, str]]] = []
        token_counts: list[list[int]] = []
        for group in groups:
            kept: list[tuple[int, str]] = []
            kept_tokens: list[int] = []
            for flat_index, text in group:
                if _remaining() <= 0:
                    raise VoyageError(
                        "timeout",
                        "Voyage operation deadline exceeded during chunk grouping",
                    )
                prepared = str(text)

                def prepare(value=prepared) -> int:
                    return count_tokens(value)

                tokens = _run_blocking_with_deadline(
                    prepare,
                    timeout=_remaining(),
                    provider="Voyage chunk preprocessing",
                )
                if tokens > _VOYAGE_CONTEXT_MAX_CHUNK_TOKENS:
                    self.last_skipped_documents.append(int(flat_index))
                    logger.warning(
                        "Skipping Voyage chunk index=%d tokens=%d limit=%d",
                        int(flat_index),
                        tokens,
                        _VOYAGE_CONTEXT_MAX_CHUNK_TOKENS,
                    )
                    continue
                kept.append((int(flat_index), prepared))
                kept_tokens.append(tokens)
            if kept:
                documents.append(kept)
                token_counts.append(kept_tokens)

        if not documents:
            return

        plan = _plan_contextualized_requests(
            token_counts,
            doc_token_budget=_VOYAGE_CONTEXT_DOCUMENT_TOKEN_BUDGET,
            request_token_budget=_VOYAGE_CONTEXT_REQUEST_TOKEN_BUDGET,
            request_chunk_budget=_VOYAGE_CONTEXT_MAX_REQUEST_CHUNKS,
            max_inputs=self.max_batch_items,
        )
        for request in plan:
            yield from self._embed_chunk_group_request(
                [[documents[d][c] for d, c in sub] for sub in request],
                deadline=deadline,
                before_dispatch=before_dispatch,
            )

    def _embed_chunk_group_request(
        self,
        request: list[list[tuple[int, str]]],
        *,
        deadline: float,
        before_dispatch: BeforeDispatch | None,
    ) -> Iterator[EmbeddedDocumentBatch]:
        # Both split shapes form a binary tree with at most one leaf per
        # chunk. Visit the left half first to preserve the planned order.
        chunk_count = sum(map(len, request))
        # ceil(log2(chunk_count)) + 1 allows for the root and a rejected leaf.
        rejections_left = 4 * ((chunk_count - 1).bit_length() + 1)
        pending = [request]
        split_request = False
        accepted_piece = False
        first_rejection: VoyageError | None = None
        while pending:
            if time.monotonic() >= deadline:
                raise VoyageError("timeout", "Voyage operation deadline exceeded")
            piece = pending.pop()
            flat_indexes = tuple(index for group in piece for index, _ in group)
            inputs = [[text for _, text in group] for group in piece]
            dispatch = (
                partial(before_dispatch, flat_indexes)
                if before_dispatch is not None else None
            )
            can_split = len(flat_indexes) > 1

            def send() -> list[list[list[float]]] | VoyageError:
                nonlocal rejections_left
                try:
                    return self._contextualized_request(
                        inputs,
                        input_type="document",
                        max_attempts=1 if before_dispatch is not None else _MAX_ATTEMPTS,
                        deadline_budget_s=deadline - time.monotonic(),
                        before_transport=dispatch,
                    )
                except VoyageError as exc:
                    if exc.kind != "bad_request" or exc.status_code != 400:
                        raise
                    rejections_left -= 1
                    if rejections_left == 0:
                        exhausted = VoyageChunkRejectionBudgetExhausted(
                            exc,
                            tuple(
                                index
                                for pending_piece in reversed(pending)
                                for group in pending_piece
                                for index, _ in group
                            ),
                        )
                        if accepted_piece:
                            # Preserve the breaker reset from the accepted piece.
                            exhausted.__cause__ = exc
                            return exhausted
                        raise exhausted from exc
                    if not (can_split or split_request):
                        raise
                    # The endpoint rejected this piece definitively. Let the
                    # siblings run without changing the breaker count.
                    return exc

            outcome = self._guarded(send)
            if isinstance(outcome, VoyageError):
                if isinstance(outcome, VoyageChunkRejectionBudgetExhausted):
                    raise outcome
                if isinstance(before_dispatch, ChunkDispatchCallbacks):
                    before_dispatch.after_rejection(outcome, can_split)
                elif not can_split and first_rejection is None:
                    first_rejection = outcome
                if not can_split:
                    continue
                split_request = True
                if len(piece) > 1:
                    midpoint = len(piece) // 2
                    pending.extend((piece[midpoint:], piece[:midpoint]))
                else:
                    chunks = piece[0]
                    midpoint = len(chunks) // 2
                    pending.extend(([chunks[midpoint:]], [chunks[:midpoint]]))
                continue

            vectors = [vector for sub_vectors in outcome for vector in sub_vectors]
            self._remember_dim(vectors)
            accepted_piece = True
            yield EmbeddedDocumentBatch(
                flat_indexes,
                tuple(tuple(vector) for vector in vectors),
            )
        # A lone rejection or budget exhaustion raises before this point.
        # Only a completed split tree can reach here without an acceptance.
        if split_request and not accepted_piece:
            self.breaker.record_failure()
        if first_rejection is not None:
            raise first_rejection

    def _sleep_within_deadline(self, delay: float, deadline: float | None) -> bool:
        """Sleep ``delay`` only if it fits the absolute deadline; else give up.

        Returns True if the caller may retry (the sleep happened within budget),
        False if the backoff would blow the deadline and the caller should stop.
        """
        if deadline is None:
            self._sleep(delay)
            return True
        remaining = deadline - time.monotonic()
        if delay >= remaining:
            return False
        self._sleep(delay)
        return True

    def _remember_dim(self, vectors: Sequence[Sequence[float]]) -> None:
        for vector in vectors:
            if not vector:
                raise EmbeddingProviderError("Voyage returned an empty embedding")
            if self._dim and len(vector) != self._dim:
                raise EmbeddingProviderError("Voyage embedding dimension changed within the process")
            self._dim = len(vector)

    def embed_document_batches(
        self,
        texts: Sequence[str],
        *,
        before_dispatch: BeforeDispatch | None = None,
    ) -> Iterator[EmbeddedDocumentBatch]:
        deadline = time.monotonic() + max(0.0, self.timeout)
        accepted: list[tuple[int, str, int]] = []
        self.last_skipped_documents = []
        for index, text in enumerate(texts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VoyageError(
                    "timeout",
                    "Voyage operation deadline exceeded during document preprocessing",
                )

            def prepare_document(value=text) -> tuple[str, int]:
                prepared = str(value)
                return prepared, count_tokens(prepared)

            try:
                text, tokens = _run_blocking_with_deadline(
                    prepare_document,
                    timeout=remaining,
                    provider="Voyage document preprocessing",
                )
            except EmbeddingProviderError as exc:
                raise VoyageError(
                    "timeout",
                    "Voyage operation deadline exceeded during document preprocessing",
                ) from exc
            if time.monotonic() >= deadline:
                raise VoyageError(
                    "timeout",
                    "Voyage operation deadline exceeded during document preprocessing",
                )
            if tokens > _VOYAGE_DOCUMENT_TOKEN_BUDGET:
                self.last_skipped_documents.append(index)
                logger.warning(
                    "Skipping Voyage document index=%d tokens=%d limit=%d",
                    index,
                    tokens,
                    _VOYAGE_DOCUMENT_TOKEN_BUDGET,
                )
                continue
            accepted.append((index, text, tokens))

        batch_indexes: list[int] = []
        batch: list[str] = []
        batch_tokens = 0
        for index, text, tokens in accepted:
            # Flush before the batch would exceed EITHER the token budget or the
            # provider's per-request item cap, so e.g. 1001 short documents split
            # into at least two requests.
            if batch and (
                batch_tokens + tokens > _VOYAGE_BATCH_TOKEN_BUDGET
                or len(batch) >= self.max_batch_items
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise VoyageError("timeout", "Voyage operation deadline exceeded")
                indexes = tuple(batch_indexes)
                if before_dispatch is not None:
                    dispatch = partial(before_dispatch, indexes)
                else:
                    dispatch = None
                vectors = self._guarded(
                    lambda current=tuple(batch), budget=remaining: self._embed_document_request(
                        current,
                        max_attempts=1 if before_dispatch is not None else _MAX_ATTEMPTS,
                        deadline_budget_s=budget,
                        before_transport=dispatch,
                    )
                )
                self._remember_dim(vectors)
                yield EmbeddedDocumentBatch(
                    indexes,
                    tuple(tuple(vector) for vector in vectors),
                )
                batch_indexes = []
                batch = []
                batch_tokens = 0
            batch_indexes.append(index)
            batch.append(text)
            batch_tokens += tokens
        if batch:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VoyageError("timeout", "Voyage operation deadline exceeded")
            indexes = tuple(batch_indexes)
            if before_dispatch is not None:
                dispatch = partial(before_dispatch, indexes)
            else:
                dispatch = None
            vectors = self._guarded(
                lambda current=tuple(batch), budget=remaining: self._embed_document_request(
                    current,
                    max_attempts=1 if before_dispatch is not None else _MAX_ATTEMPTS,
                    deadline_budget_s=budget,
                    before_transport=dispatch,
                )
            )
            self._remember_dim(vectors)
            yield EmbeddedDocumentBatch(
                indexes,
                tuple(tuple(vector) for vector in vectors),
            )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            list(vector)
            for batch in self.embed_document_batches(texts)
            for vector in batch.vectors
        ]

    def _query_request(
        self, text: str, *, timeout: float | None, deadline_budget_s: float,
        retry_after_budget_s: float = _RETRY_AFTER_BUDGET_S,
    ) -> list[float]:
        """Embed one query vector, routing context models to the right endpoint.

        Per the Voyage docs a context model embeds a query on the SAME
        contextualized endpoint with ``input_type="query"`` and a single-item
        inner list (``inputs=[[query]]``); non-context models keep the flat
        ``/v1/embeddings`` query path unchanged.
        """
        if self._is_context:
            nested = self._contextualized_request(
                [[str(text)]], input_type="query", timeout=timeout,
                retry_after_budget_s=retry_after_budget_s,
                deadline_budget_s=deadline_budget_s,
            )
            return nested[0][0]
        return self._request(
            (str(text),), input_type="query", timeout=timeout,
            retry_after_budget_s=retry_after_budget_s,
            deadline_budget_s=deadline_budget_s,
        )[0]

    def embed_query(self, text: str) -> list[float]:
        # Normal (non-interactive) query embedding also gets ONE absolute
        # deadline across every attempt AND its backoff sleeps, so a tiny
        # configured timeout returns in ~that budget instead of stacking
        # per-attempt timeouts plus exponential backoff.
        vector = self._guarded(
            lambda: self._query_request(
                text, timeout=None, deadline_budget_s=self.timeout
            )
        )
        self._remember_dim([vector])
        return vector

    def embed_query_interactive(self, text: str, *, timeout: float) -> list[float]:
        """Embed a latency-sensitive query under one absolute time budget.

        Retries are allowed only insofar as they fit ``timeout`` — the single
        monotonic deadline covers every attempt plus any backoff, so a tiny
        budget returns within that budget instead of stacking per-attempt waits.
        """
        vector = self._guarded(
            lambda: self._query_request(
                text, timeout=timeout, retry_after_budget_s=0.0,
                deadline_budget_s=timeout,
            )
        )
        self._remember_dim([vector])
        return vector

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        timeout: float,
        model: str = _VOYAGE_RERANK_MODEL,
    ) -> list[tuple[int, float]]:
        """Cross-encoder rerank ``documents`` against ``query`` in one API call.

        Returns ``(original_index, relevance_score)`` pairs ordered by descending
        relevance under a single absolute ``timeout`` budget. Callers treat any
        raised error as "skip rerank" and fall back to their prior order.
        """
        docs = [str(document) for document in documents]
        if not docs:
            return []
        budget = max(0.001, float(timeout))
        deadline = time.monotonic() + budget
        api_key = lcm_env_get("VOYAGE_API_KEY", "").strip()
        if not api_key:
            raise VoyageError("auth", "VOYAGE_API_KEY is not set")
        payload: dict[str, Any] = {
            "model": str(model),
            "query": str(query),
            "documents": docs,
            "truncation": True,
        }
        if top_k is not None:
            payload["top_k"] = int(top_k)
        response = self._transport(
            url=_VOYAGE_RERANK_URL,
            payload=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=budget,
        )
        if not (200 <= response.status < 300):
            raise self._error(response, include_body=False)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise VoyageError("timeout", "Voyage rerank deadline exceeded")

        def parse() -> list[tuple[int, float]]:
            data = _response_json(response, provider="Voyage rerank")
            rows = data.get("data")
            if not isinstance(rows, list):
                raise EmbeddingProviderError(
                    "Voyage rerank response did not contain result data"
                )
            ranked: list[tuple[int, float]] = []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                index = int(row.get("index", -1))
                if not 0 <= index < len(docs):
                    continue
                ranked.append((index, float(row.get("relevance_score", 0.0))))
            ranked.sort(key=lambda item: (-item[1], item[0]))
            return ranked

        return _run_blocking_with_deadline(
            parse, timeout=remaining, provider="Voyage rerank response processing"
        )


class OllamaProvider(_InputBoundedProvider, _ResilientProvider):
    provider_id = "ollama"

    def __init__(
        self,
        model: str,
        *,
        config: LCMConfig | None = None,
        base_url: str = "http://127.0.0.1:11434",
        transport: HttpTransport | None = None,
        timeout: float = 3.0,
        sleeper: Callable[[float], None] = time.sleep,
        breaker: EmbeddingCircuitBreaker | None = None,
        spend_guard: EmbeddingSpendGuard | None = None,
    ) -> None:
        super().__init__(breaker=breaker, spend_guard=spend_guard)
        self._model_id = str(model).strip()
        if not self._model_id:
            raise ValueError("Ollama embedding model must not be empty")
        self.base_url = str(base_url).strip().rstrip("/") or "http://127.0.0.1:11434"
        self._transport = transport or _default_http_transport
        self.timeout = float(timeout)
        self._sleep = sleeper
        self._dim = 0
        self._query_prefix = getattr(config, "embedding_query_prefix", "")
        self._document_prefix = getattr(config, "embedding_document_prefix", "")
        self.identity_revision_suffix = embedding_prefix_suffix(config, self.provider_id)
        self._init_input_bound(config)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _request(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        request_timeout = self.timeout if timeout is None else max(0.001, float(timeout))
        attempts = max(1, int(max_attempts))
        deadline = (
            time.monotonic() + max(0.0, float(deadline_budget_s))
            if deadline_budget_s is not None
            else None
        )
        for attempt in range(attempts):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EmbeddingProviderError("Ollama operation deadline exceeded")
            if before_transport is not None:
                before_transport()
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProviderPreDispatchError(
                        "Ollama operation deadline exceeded before transport"
                    )
                attempt_timeout = min(request_timeout, remaining)
            else:
                attempt_timeout = request_timeout
            try:
                response = self._transport(
                    url=f"{self.base_url}/api/embed",
                    # truncate=false so oversized input fails loudly instead of
                    # being silently truncated to a misleading embedding.
                    payload={
                        "model": self.model_id,
                        "input": list(texts),
                        "truncate": False,
                    },
                    headers={"Content-Type": "application/json"},
                    timeout=attempt_timeout,
                )
            except (OSError, TimeoutError, urllib.error.URLError) as exc:
                # Remote/local daemon acceptance is ambiguous after transport
                # begins, so an automatic identical resend is not safe.
                raise EmbeddingProviderError(f"Ollama network error: {exc}") from exc
            if not 200 <= response.status < 300:
                raise self._http_failure(response, provider="Ollama")
            remaining = (
                None if deadline is None else deadline - time.monotonic()
            )
            if remaining is not None and remaining <= 0:
                raise EmbeddingProviderError(
                    "Ollama operation deadline exceeded before response processing"
                )

            def parse_success() -> list[list[float]]:
                payload = _response_json(response, provider="Ollama")
                raw = payload.get("embeddings")
                if raw is None and "embedding" in payload:
                    raw = [payload["embedding"]]
                parsed = _coerce_vectors(raw, provider="Ollama")
                if len(parsed) != len(texts):
                    raise EmbeddingProviderError(
                        "Ollama returned a different number of embeddings than requested"
                    )
                return parsed

            vectors = (
                parse_success()
                if remaining is None
                else _run_blocking_with_deadline(
                    parse_success,
                    timeout=remaining,
                    provider="Ollama response processing",
                )
            )
            if deadline is not None and time.monotonic() >= deadline:
                raise EmbeddingProviderError(
                    "Ollama operation deadline exceeded during response processing"
                )
            return vectors
        raise EmbeddingProviderError("Ollama embedding request failed")

    def _embed(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._guarded(
            lambda: self._request(
                tuple(str(text) for text in texts),
                timeout=timeout,
                max_attempts=max_attempts,
                deadline_budget_s=deadline_budget_s,
                before_transport=before_transport,
            )
        )
        for vector in vectors:
            if not vector:
                raise EmbeddingProviderError("Ollama returned an empty embedding")
            if self._dim and len(vector) != self._dim:
                raise EmbeddingProviderError("Ollama embedding dimension changed within the process")
            self._dim = len(vector)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        # Normal operations also get ONE absolute deadline across attempts +
        # backoff (self.timeout), so retryable failures cannot stack backoff
        # sleeps beyond the configured budget.
        # Inputs are bounded before the payload is built: the route refuses an
        # oversized input outright, and a refused input embeds nothing.
        self._input().reset()
        return self._embed_bounded_documents(
            self._bound_inputs([self._document_prefix + str(text) for text in texts]),
            deadline_budget_s=self.timeout,
        )

    # Shared: OpenAICompatibleProvider reuses this method object; keep it provider-neutral.
    def embed_document_batches(
        self,
        texts: Sequence[str],
        *,
        before_dispatch: BeforeDispatch | None = None,
    ) -> Iterator[EmbeddedDocumentBatch]:
        normalized = tuple(self._document_prefix + str(text) for text in texts)
        if not normalized:
            return
        self._input().reset()
        indexes = tuple(range(len(normalized)))
        # Bound before dispatch, and re-send the SAME indexes under a halved
        # window if the route still refuses (see _embed_bounded_documents): one
        # oversized summary used to fail the whole request and lose every vector
        # in it, which is how whole backfills came home empty.
        normalized = tuple(self._bound_inputs(normalized, indexes=indexes))
        vectors = self._embed_bounded_documents(
            normalized,
            max_attempts=1 if before_dispatch is not None else _MAX_ATTEMPTS,
            deadline_budget_s=self.timeout,
            before_transport=(
                (lambda: before_dispatch(indexes))
                if before_dispatch is not None
                else None
            ),
        )
        yield EmbeddedDocumentBatch(
            indexes,
            tuple(tuple(vector) for vector in vectors),
        )

    def embed_query(self, text: str) -> list[float]:
        # The bound applies to the wire text (prefix included) so a query cannot
        # slip past it by the width of the prefix.
        return self._embed(
            (self._input().bound_text(self._query_prefix + text),),
            deadline_budget_s=self.timeout,
        )[0]

    def embed_query_interactive(self, text: str, *, timeout: float) -> list[float]:
        """Embed a latency-sensitive query under one absolute time budget."""
        return self._embed(
            (self._input().bound_text(self._query_prefix + text),),
            timeout=timeout,
            deadline_budget_s=timeout,
        )[0]


def _load_fastembed():
    """Import the optional dependency in one patchable location."""
    from fastembed import TextEmbedding

    return TextEmbedding


class OpenAICompatibleProvider(_InputBoundedProvider, _ResilientProvider):
    """OpenAI-compatible ``/v1/embeddings`` provider (SiliconFlow, etc.).

    Local patch (Vocllum): hermes-lcm ships only voyage/ollama/fastembed.
    This provider reuses any OpenAI-format embeddings endpoint — e.g.
    SiliconFlow's ``BAAI/bge-m3`` — so the operator can share the same
    embedding service already used by OpenViking instead of running a
    second local model server.

    Env contract (via LCMConfig):
      LCM_EMBEDDING_PROVIDER=openai-compatible
      LCM_EMBEDDING_MODEL=BAAI/bge-m3
      LCM_EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
      LCM_EMBEDDING_API_KEY=...   (falls back to SILICONFLOW_API_KEY)
    """

    provider_id = "openai-compatible"

    def __init__(
        self,
        model: str,
        *,
        config: LCMConfig | None = None,
        base_url: str = "",
        api_key_env: str = "LCM_EMBEDDING_API_KEY",
        transport: HttpTransport | None = None,
        timeout: float = 3.0,
        sleeper: Callable[[float], None] = time.sleep,
        breaker: EmbeddingCircuitBreaker | None = None,
        spend_guard: EmbeddingSpendGuard | None = None,
    ) -> None:
        super().__init__(breaker=breaker, spend_guard=spend_guard)
        self._model_id = str(model).strip()
        if not self._model_id:
            raise ValueError("OpenAI-compatible embedding model must not be empty")
        self.base_url = str(base_url).strip().rstrip("/")
        if not self.base_url:
            raise ValueError(
                "LCM_EMBEDDING_BASE_URL must be set for openai-compatible provider"
            )
        self.api_key_env = str(api_key_env).strip() or "LCM_EMBEDDING_API_KEY"
        self._transport = transport or _default_http_transport
        self.timeout = float(timeout)
        self._sleep = sleeper
        self._dim = 0
        self._query_prefix = getattr(config, "embedding_query_prefix", "")
        self._document_prefix = getattr(config, "embedding_document_prefix", "")
        self.identity_revision_suffix = embedding_prefix_suffix(config, self.provider_id)
        self._init_input_bound(config)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _request(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        api_key = lcm_env_get(self.api_key_env, "").strip()
        if not api_key:
            # Convenience fallback: SiliconFlow key name used by OpenViking.
            api_key = lcm_env_get("SILICONFLOW_API_KEY", "").strip()
        if not api_key:
            raise EmbeddingProviderError(
                f"{self.api_key_env} (or SILICONFLOW_API_KEY) is not set"
            )
        request_timeout = self.timeout if timeout is None else max(0.001, float(timeout))
        attempts = max(1, int(max_attempts))
        deadline = (
            time.monotonic() + max(0.0, float(deadline_budget_s))
            if deadline_budget_s is not None
            else None
        )
        for attempt in range(attempts):
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EmbeddingProviderError(
                        "OpenAI-compatible operation deadline exceeded"
                    )
            if before_transport is not None:
                before_transport()
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProviderPreDispatchError(
                        "OpenAI-compatible operation deadline exceeded before transport"
                    )
                attempt_timeout = min(request_timeout, remaining)
            else:
                attempt_timeout = request_timeout
            try:
                response = self._transport(
                    url=f"{self.base_url}/embeddings",
                    payload={
                        "model": self.model_id,
                        "input": list(texts),
                    },
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=attempt_timeout,
                )
            except (OSError, TimeoutError, urllib.error.URLError) as exc:
                # Transport start makes an automatic identical resend unsafe.
                raise EmbeddingProviderError(
                    f"OpenAI-compatible network error: {exc}"
                ) from exc
            if not 200 <= response.status < 300:
                raise self._http_failure(response, provider="OpenAI-compatible")
            remaining = (
                None if deadline is None else deadline - time.monotonic()
            )
            if remaining is not None and remaining <= 0:
                raise EmbeddingProviderError(
                    "OpenAI-compatible operation deadline exceeded before response processing"
                )

            def parse_success() -> list[list[float]]:
                payload = _response_json(response, provider="OpenAI-compatible")
                raw = payload.get("data")
                if isinstance(raw, list):
                    ordered = sorted(
                        raw, key=lambda row: int(row.get("index", 0))
                        if isinstance(row, dict)
                        else 0
                    )
                    rows = [
                        row.get("embedding")
                        for row in ordered
                        if isinstance(row, dict)
                    ]
                else:
                    rows = None
                parsed = _coerce_vectors(rows, provider="OpenAI-compatible")
                if len(parsed) != len(texts):
                    raise EmbeddingProviderError(
                        "OpenAI-compatible returned a different number of embeddings than requested"
                    )
                return parsed

            vectors = (
                parse_success()
                if remaining is None
                else _run_blocking_with_deadline(
                    parse_success,
                    timeout=remaining,
                    provider="OpenAI-compatible response processing",
                )
            )
            if deadline is not None and time.monotonic() >= deadline:
                raise EmbeddingProviderError(
                    "OpenAI-compatible operation deadline exceeded during response processing"
                )
            return vectors
        raise EmbeddingProviderError("OpenAI-compatible embedding request failed")

    def _embed(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        deadline_budget_s: float | None = None,
        before_transport: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._guarded(
            lambda: self._request(
                tuple(str(text) for text in texts),
                timeout=timeout,
                max_attempts=max_attempts,
                deadline_budget_s=deadline_budget_s,
                before_transport=before_transport,
            )
        )
        for vector in vectors:
            if not vector:
                raise EmbeddingProviderError(
                    "OpenAI-compatible returned an empty embedding"
                )
            if self._dim and len(vector) != self._dim:
                raise EmbeddingProviderError(
                    "OpenAI-compatible embedding dimension changed within the process"
                )
            self._dim = len(vector)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        # Same bound as the Ollama path: an oversized input is refused by the
        # route, and a refused input embeds nothing.
        self._input().reset()
        return self._embed_bounded_documents(
            self._bound_inputs([self._document_prefix + str(text) for text in texts]),
            deadline_budget_s=self.timeout,
        )

    # Both HTTP providers use the same lazy batch adapter around self._embed.
    embed_document_batches = OllamaProvider.embed_document_batches

    def embed_query(self, text: str) -> list[float]:
        # The bound applies to the wire text (prefix included) so a query cannot
        # slip past it by the width of the prefix.
        return self._embed(
            (self._input().bound_text(self._query_prefix + text),),
            deadline_budget_s=self.timeout,
        )[0]

    def embed_query_interactive(self, text: str, *, timeout: float) -> list[float]:
        """Embed a latency-sensitive query under one absolute time budget."""
        return self._embed(
            (self._input().bound_text(self._query_prefix + text),),
            timeout=timeout,
            deadline_budget_s=timeout,
        )[0]


class FastembedProvider(_ResilientProvider):
    provider_id = "fastembed"

    def __init__(
        self,
        model: str,
        *,
        cache_dir: str | Path | None = None,
        timeout: float = 3.0,
        breaker: EmbeddingCircuitBreaker | None = None,
        spend_guard: EmbeddingSpendGuard | None = None,
    ) -> None:
        super().__init__(breaker=breaker, spend_guard=spend_guard)
        self._model_id = str(model).strip()
        if not self._model_id:
            raise ValueError("FastEmbed embedding model must not be empty")
        if cache_dir is None:
            cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", "").strip() or Path.home() / ".cache" / "fastembed"
        self.cache_dir = Path(cache_dir)
        self.timeout = float(timeout)
        self._model: Any = None
        self._dim = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def _construct(self, *, allow_download: bool) -> Any:
        key = self._cache_key()
        with _FASTEMBED_MODEL_LOCK:
            if key in _FASTEMBED_MODELS:
                return _FASTEMBED_MODELS[key]
        model = self._construct_uncached(allow_download=allow_download)
        with _FASTEMBED_MODEL_LOCK:
            return _FASTEMBED_MODELS.setdefault(key, model)

    def _cache_key(self) -> tuple[str, str, int]:
        # #1586: one intra-op thread per process for bge-small, not a CPU quota.
        threads = 1 if self.model_id == "BAAI/bge-small-en-v1.5" else _FASTEMBED_THREADS
        return self.model_id, str(self.cache_dir.resolve()), threads

    def _construct_uncached(self, *, allow_download: bool) -> Any:
        try:
            text_embedding = _load_fastembed()
        except ImportError as exc:
            raise ProviderUnavailable(
                "FastEmbed is not installed; install the optional fastembed dependency"
            ) from exc
        try:
            return text_embedding(
                model_name=self.model_id,
                cache_dir=str(self.cache_dir),
                threads=self._cache_key()[2],
                local_files_only=not allow_download,
            )
        except Exception as exc:
            if allow_download:
                raise EmbeddingProviderError(
                    f"FastEmbed warmup failed for {self.model_id}: {exc}"
                ) from exc
            raise ProviderNotWarmedUp(
                f"FastEmbed model {self.model_id!r} is not cached locally; "
                "run /lcm embed warmup"
            ) from exc

    def _ensure_local(self, *, allow_download: bool = False) -> Any:
        if self._model is None:
            key = self._cache_key()
            with _FASTEMBED_MODEL_LOCK:
                build_lock = _FASTEMBED_BUILD_LOCKS.setdefault((key, allow_download), threading.Lock())
            # Serialize each construction mode outside the cache lock. Queries
            # load cached files only, independently of a warmup's network I/O.
            with build_lock:
                with _FASTEMBED_MODEL_LOCK:
                    model = _FASTEMBED_MODELS.get(key)
                if model is None:
                    model = self._construct(allow_download=allow_download)
                with _FASTEMBED_MODEL_LOCK:
                    self._model = _FASTEMBED_MODELS.setdefault(key, model)
        return self._model

    def _embed(
        self,
        texts: Sequence[str],
        *,
        query: bool = False,
        before_dispatch: Callable[[], None] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        deadline = time.monotonic() + max(0.0, self.timeout)

        def encode() -> list[list[float]]:
            return _run_blocking_with_deadline(
                lambda: self._encode_local(
                    texts,
                    query=query,
                    before_dispatch=before_dispatch,
                    deadline=deadline,
                ),
                timeout=deadline - time.monotonic(),
                provider="FastEmbed",
            )

        vectors = self._guarded(encode)
        if len(vectors) != len(texts):
            raise EmbeddingProviderError(
                "FastEmbed returned a different number of embeddings than requested"
            )
        for vector in vectors:
            if not vector:
                raise EmbeddingProviderError("FastEmbed returned an empty embedding")
            if self._dim and len(vector) != self._dim:
                raise EmbeddingProviderError("FastEmbed embedding dimension changed within the process")
            self._dim = len(vector)
        return vectors

    def _encode_local(
        self,
        texts: Sequence[str],
        *,
        query: bool,
        before_dispatch: Callable[[], None] | None = None,
        deadline: float | None = None,
    ) -> list[list[float]]:
        model = self._ensure_local()
        if deadline is not None and time.monotonic() >= deadline:
            raise ProviderPreDispatchError(
                "FastEmbed operation deadline exceeded before dispatch"
            )
        if before_dispatch is not None:
            before_dispatch()
        if deadline is not None and time.monotonic() >= deadline:
            raise ProviderPreDispatchError(
                "FastEmbed operation deadline exceeded before encode"
            )
        # FastEmbed models are asymmetric: queries and passages get different
        # instruction prefixes. Use the query-specific API for queries.
        encode = model.query_embed if query else model.embed
        return _coerce_vectors(list(encode(list(texts))), provider="FastEmbed")

    def warmup(self) -> list[float]:
        """The only path allowed to download a missing FastEmbed model."""
        if self._model is None:
            try:
                self._ensure_local()
            except ProviderNotWarmedUp:
                self._ensure_local(allow_download=True)
        return self.embed_query("warmup")

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(tuple(str(text) for text in texts), query=False)

    def embed_document_batches(
        self,
        texts: Sequence[str],
        *,
        before_dispatch: BeforeDispatch | None = None,
    ) -> Iterator[EmbeddedDocumentBatch]:
        normalized = tuple(str(text) for text in texts)
        if not normalized:
            return
        indexes = tuple(range(len(normalized)))
        vectors = self._embed(
            normalized,
            query=False,
            before_dispatch=(
                (lambda: before_dispatch(indexes))
                if before_dispatch is not None
                else None
            ),
        )
        yield EmbeddedDocumentBatch(
            indexes,
            tuple(tuple(vector) for vector in vectors),
        )

    def embed_query(self, text: str) -> list[float]:
        return self._embed((str(text),), query=True)[0]


def resolve_provider(
    config: LCMConfig, *, for_backfill: bool = False
) -> EmbeddingProvider | None:
    """Resolve inert embedding config without making provider calls.

    ``for_backfill`` selects the bulk-operation contract. It bypasses the
    interactive per-minute spend guard and uses the separate backfill timeout:
    bulk ``lcm embed backfill --apply`` embeds thousands of documents (e.g.
    ~1920 docs at batch 32 → ~60 provider calls), and neither its call volume
    nor a normal document batch/local model load should be governed by the
    latency-sensitive query policy. The backfill worker retains its own
    operation budget and renewable lease.

    The query path (``for_backfill=False``) gets an explicit, configurable
    sliding-window guard from ``embedding_query_spend_{max_calls,window_seconds,
    backoff_seconds}`` (env ``LCM_EMBEDDING_QUERY_SPEND_*``), defaulting to a
    generous ceiling. The historical implicit default here was the strict
    ``EmbeddingSpendGuard()`` (60/60s/60s) -- a backfill-economy control that
    silently gutted retrieval when a tight query loop crossed 60 calls/window
    and every further call was rejected pre-network with ``ProviderRateLimited``
    (451 query embeds ≈ 9k tokens ≈ negligible spend). ``max_calls=0`` disables
    the guard entirely; the circuit breaker still trips on real failures.
    """
    provider = normalize_embedding_provider(getattr(config, "embedding_provider", ""))
    model = effective_embedding_model(getattr(config, "embedding_provider", ""), getattr(config, "embedding_model", ""))
    if not provider and not model:
        return None
    if not provider or not model:
        raise ProviderUnavailable(
            "LCM_EMBEDDING_PROVIDER and LCM_EMBEDDING_MODEL must both be set"
        )
    # max_calls=0 disables the sliding-window guard (allows() always True,
    # record_call() a no-op); the circuit breaker still trips on failures.
    if for_backfill:
        spend_guard = EmbeddingSpendGuard(max_calls=0)
    else:
        spend_guard = EmbeddingSpendGuard(
            max_calls=int(getattr(config, "embedding_query_spend_max_calls", 600)),
            window_seconds=float(
                getattr(config, "embedding_query_spend_window_seconds", 60.0)
            ),
            backoff_seconds=float(
                getattr(config, "embedding_query_spend_backoff_seconds", 60.0)
            ),
        )
    timeout_field = (
        "embedding_backfill_timeout_s"
        if for_backfill
        else "embedding_query_timeout_s"
    )
    timeout_default = 120.0 if for_backfill else 3.0
    timeout = float(getattr(config, timeout_field, timeout_default))
    if embedding_provider_id(provider) == "voyage":
        return VoyageProvider(
            model,
            timeout=timeout,
            spend_guard=spend_guard,
            max_batch_items=int(
                getattr(config, "embedding_max_batch_items", _VOYAGE_MAX_BATCH_ITEMS)
            ),
        )
    if embedding_provider_id(provider) == "ollama":
        return OllamaProvider(
            model, config=config,
            base_url=getattr(config, "ollama_base_url", "http://127.0.0.1:11434"),
            timeout=timeout,
            spend_guard=spend_guard,
        )
    if embedding_provider_id(provider) == "fastembed":
        return FastembedProvider(
            model, timeout=timeout, spend_guard=spend_guard
        )
    if embedding_provider_id(provider) == "openai-compatible":
        return OpenAICompatibleProvider(
            model, config=config,
            base_url=getattr(config, "embedding_base_url", ""),
            api_key_env=getattr(config, "embedding_api_key_env", "LCM_EMBEDDING_API_KEY"),
            timeout=timeout,
            spend_guard=spend_guard,
        )
    raise ProviderUnavailable(
        f"Unsupported embedding provider {provider!r}; use voyage, ollama, "
        "fastembed, or openai-compatible (SiliconFlow)"
    )


def probe_provider_availability(config: LCMConfig) -> dict[str, Any]:
    """Cheaply decide whether configured embeddings could actually run.

    This is a diagnostic probe for ``lcm_doctor``. It is deliberately inert and
    offline-safe: it never downloads a model, never opens a socket, never issues
    a paid API call, and never warms a provider up. Availability is established
    only by inspecting configuration, import specs, and environment variables.

    Local providers are probed with :func:`importlib.util.find_spec`, which
    locates a module without executing it. Remote providers are probed only for
    credential presence, because reachability cannot be established without a
    network round-trip. A provider whose liveness genuinely cannot be judged
    offline reports ``available`` with ``probed=False`` rather than guessing.

    Returns a mapping with ``available`` (bool), ``provider``, ``model``,
    ``probed`` (whether a real availability signal was obtained) and a
    ``detail`` string written for an operator.
    """
    provider = str(getattr(config, "embedding_provider", "") or "").strip().lower()
    model = effective_embedding_model(getattr(config, "embedding_provider", ""), getattr(config, "embedding_model", ""))

    def result(available: bool, detail: str, *, probed: bool = True) -> dict[str, Any]:
        return {
            "available": available,
            "provider": provider or None,
            "model": model or None,
            "probed": probed,
            "detail": detail,
        }

    if not provider and not model:
        return result(
            False,
            "embeddings are enabled but LCM_EMBEDDING_PROVIDER and "
            "LCM_EMBEDDING_MODEL are unset",
        )
    if not provider or not model:
        missing = "LCM_EMBEDDING_PROVIDER" if not provider else "LCM_EMBEDDING_MODEL"
        return result(
            False,
            f"embeddings are enabled but {missing} is unset; both must be set",
        )

    if embedding_provider_id(provider) == "fastembed":
        if importlib.util.find_spec("fastembed") is None:
            return result(
                False,
                "FastEmbed is not installed; install the dependency companion with "
                "`hermes plugins install electricsheephq/lcm-x/companions/"
                "hermes-lcm-x-local-embeddings --ref <LCM-X-40-character-SHA>`; "
                f"if already installed, run `{companion_enable_command()}`. Restart Hermes after enable; "
                f"see {plugin_docs_url('docs/embeddings-setup.md', _plugin_metadata()['version'])}",
            )
        return result(True, "fastembed is importable")

    if embedding_provider_id(provider) == "voyage":
        if not lcm_env_get("VOYAGE_API_KEY", "").strip():
            return result(False, "VOYAGE_API_KEY is not set")
        return result(
            True,
            "VOYAGE_API_KEY is set; endpoint reachability not probed (offline check)",
            probed=False,
        )

    if embedding_provider_id(provider) == "openai-compatible":
        api_key_env = str(
            getattr(config, "embedding_api_key_env", "LCM_EMBEDDING_API_KEY")
            or "LCM_EMBEDDING_API_KEY"
        ).strip()
        has_key = bool(
            lcm_env_get(api_key_env, "").strip()
            or lcm_env_get("SILICONFLOW_API_KEY", "").strip()
        )
        if not has_key:
            return result(
                False, f"{api_key_env} (or SILICONFLOW_API_KEY) is not set"
            )
        if not str(getattr(config, "embedding_base_url", "") or "").strip():
            return result(False, "LCM_EMBEDDING_BASE_URL is not set")
        return result(
            True,
            "credentials and base URL are set; endpoint reachability not probed "
            "(offline check)",
            probed=False,
        )

    if embedding_provider_id(provider) == "ollama":
        return result(
            True,
            "ollama daemon reachability not probed (offline check); verify with "
            "`/lcm embed warmup` if semantic recall looks empty",
            probed=False,
        )

    return result(
        False,
        f"unsupported embedding provider {provider!r}; use voyage, ollama, "
        "fastembed, or openai-compatible (SiliconFlow)",
    )


def fastembed_download_size_note(model_id: str) -> str:
    """Return a deliberately approximate, operator-facing download size note."""
    known = {
        "BAAI/bge-small-en-v1.5": "about 130 MB",
        "sentence-transformers/all-MiniLM-L6-v2": "about 90 MB",
    }
    return known.get(model_id, "model-dependent; verify available disk space")
