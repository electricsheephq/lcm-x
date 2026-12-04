"""Offline HTTP transport for the two Voyage embedding endpoints used by LCM-X."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import struct
from threading import Lock
import time
from typing import Any
from urllib.parse import urlsplit

import pytest

from hermes_lcm import embedding_provider, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import HttpResponse, VoyageProvider


_PLAIN_TOKEN_CAPS = {"voyage-4-large": 120_000, "voyage-4": 320_000, "voyage-4-lite": 1_000_000}
_ESTIMATE_TOKENS = partial(tokens.count_tokens_with_encoder, encoder=None)
_MINUTE = 60


class FakeClock:
    def __init__(self) -> None:
        self._time = Fraction(0)

    def now(self) -> float:
        return float(self._time)

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("a monotonic clock cannot go backwards")
        self._time += Fraction(str(seconds))


@dataclass(frozen=True)
class VoyageRequest:
    """Transient request passed to failure predicates. The log omits its payload."""

    sequence: int
    endpoint: str
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class FailureRule:
    """Inject the first matching outcome, using a 1-based sequence or predicate."""

    outcome: int | type[OSError]
    sequence: int | None = None
    predicate: Callable[[VoyageRequest], bool] | None = None
    retry_after: int = 1
    once: bool = True

    def __post_init__(self) -> None:
        if (self.sequence is None) == (self.predicate is None):
            raise ValueError("specify exactly one failure selector")
        if self.sequence is not None and self.sequence < 1:
            raise ValueError("failure sequence starts at 1")
        if isinstance(self.outcome, int):
            if self.outcome not in {400, 401, 429, 500, 503}:
                raise ValueError("unsupported synthetic HTTP status")
        elif not isinstance(self.outcome, type) or not issubclass(self.outcome, OSError):
            raise ValueError("outcome must be an HTTP status or an OSError subclass")
        if self.retry_after < 0:
            raise ValueError("Retry-After cannot be negative")

    def matches(self, request: VoyageRequest) -> bool:
        if self.predicate is not None:
            return self.predicate(request)
        return self.sequence == request.sequence


@dataclass(frozen=True)
class RequestRecord:
    sequence: int
    time: float
    endpoint: str
    model: str
    inner_lists: int
    chunks: int
    tokens: int
    status: int | None
    retry_after: int | None
    text_hashes: tuple[str, ...]
    transport_error: str | None


@dataclass
class VoyageCounters:
    requests: int = 0
    successes: int = 0
    bad_requests: int = 0
    cap_violations: int = 0
    rate_limited: int = 0
    injected_failures: int = 0


class _Bucket:
    def __init__(self, limit: int, now: Fraction) -> None:
        if limit < 0:
            raise ValueError("bucket limit cannot be negative")
        self.limit = limit
        self.available = Fraction(limit)
        self.updated = now

    def wait(self, cost: int, now: Fraction) -> Fraction | int:
        if cost > self.limit:
            # There is no finite wait. Send a positive refill-window hint every time.
            return _MINUTE
        rate = Fraction(self.limit, _MINUTE)
        self.available = min(self.limit, self.available + (now - self.updated) * rate)
        self.updated = now
        if cost <= self.available:
            return 0
        return (cost - self.available) / rate


def _vector(text: str, dimension: int) -> tuple[float, ...]:
    values = struct.unpack(f"{dimension}b", hashlib.shake_256(text.encode()).digest(dimension))
    norm = math.sqrt(sum(value * value for value in values))
    if not norm:
        return (1.0,) + (0.0,) * (dimension - 1)
    packed = struct.pack(f"<{dimension}f", *(value / norm for value in values))
    return struct.unpack(f"<{dimension}f", packed)


def _unexpected_sleep(seconds: float) -> None:
    raise AssertionError(f"Voyage asked to wait {seconds}s; pass sleeper=clock.advance to test retries")


class VoyageStub:
    """Voyage transport with deterministic text vectors and caller-controlled time.

    The default counts with LCM-X's offline character estimator, which its
    planner uses when the tokenizer is unavailable. Voyage can count differently.
    Model-specific overrides update the default plain token-cap table. The two
    buckets start full, refill continuously, and charge accepted requests only.
    Plain requests log zero inner lists and one chunk per input text.
    """

    def __init__(
        self,
        *,
        plain_max_inputs: int = 1_000,
        plain_token_caps: Mapping[str, int] | None = None,
        plain_default_token_cap: int = 120_000,
        context_max_inner_lists: int = 1_000,
        context_max_tokens: int = 120_000,
        context_max_chunks: int = 16_000,
        context_max_inner_list_tokens: int = 32_000,
        count_tokens: Callable[[str], int] = _ESTIMATE_TOKENS,
        tokens_per_minute: int | None = 3_000_000,
        requests_per_minute: int | None = 2_000,
        clock: Callable[[], float] = time.monotonic,
        failures: Sequence[FailureRule] = (),
        log_path: str | Path | None = None,
    ) -> None:
        self.plain_max_inputs = plain_max_inputs
        self.plain_token_caps = _PLAIN_TOKEN_CAPS | (plain_token_caps or {})
        self.plain_default_token_cap = plain_default_token_cap
        self.context_max_inner_lists = context_max_inner_lists
        self.context_max_tokens = context_max_tokens
        self.context_max_chunks = context_max_chunks
        self.context_max_inner_list_tokens = context_max_inner_list_tokens
        self.count_tokens = count_tokens
        self.log: list[RequestRecord] = []
        self.counters = VoyageCounters()
        self._log_path = Path(log_path) if log_path is not None else None
        self._clock = clock
        self._failures = tuple(failures)
        self._used_rules: set[int] = set()
        self._lock = Lock()
        now = Fraction(str(clock()))
        self._buckets = tuple(
            _Bucket(limit, now) if limit is not None else None
            for limit in (tokens_per_minute, requests_per_minute)
        )

    def make_provider(
        self, model: str, *, sleeper: Callable[[float], None] = _unexpected_sleep, **kwargs: Any
    ) -> VoyageProvider:
        """Bind the transport and sleeper; use installed() for offline planner/auth setup."""
        return VoyageProvider(model, transport=self, sleeper=sleeper, **kwargs)

    @contextmanager
    def installed(
        self, *, sleeper: Callable[[float], None] = _unexpected_sleep
    ) -> Iterator["VoyageStub"]:
        """Use this transport for new Voyage resolutions, with offline token estimation."""
        original_init = VoyageProvider.__init__

        def init(provider: VoyageProvider, model: str, **kwargs: Any) -> None:
            if kwargs.get("transport") is None:
                kwargs["transport"] = self
            kwargs.setdefault("sleeper", sleeper)
            original_init(provider, model, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(VoyageProvider, "__init__", init)
            patch.setattr(embedding_provider, "count_tokens", _ESTIMATE_TOKENS)
            patch.setenv("VOYAGE_API_KEY", "voyage-stub-test-key")
            yield self

    def verify_transport(self, config: LCMConfig) -> None:
        """Check normal and backfill resolution for the configured and chunk models."""
        chunk_model = embedding_provider.default_chunk_model(
            config.embedding_provider, config.embedding_model
        )
        for settings in (config, replace(config, embedding_model=chunk_model)):
            for for_backfill in (False, True):
                provider = embedding_provider.resolve_provider(settings, for_backfill=for_backfill)
                if not isinstance(provider, VoyageProvider) or provider._transport is not self:
                    raise RuntimeError("configuration did not resolve to a Voyage provider using this stub")

    def _cap_violation(self, request: VoyageRequest, group_tokens: list[int], chunks: int) -> bool:
        total = sum(group_tokens)
        if request.endpoint == "/v1/embeddings":
            model = request.payload["model"]
            return len(group_tokens) > self.plain_max_inputs or total > self.plain_token_caps.get(
                model, self.plain_default_token_cap
            )
        return (
            len(group_tokens) > self.context_max_inner_lists
            or total > self.context_max_tokens
            or chunks > self.context_max_chunks
            or max(group_tokens, default=0) > self.context_max_inner_list_tokens
        )

    def _match_failure(self, request: VoyageRequest) -> FailureRule | None:
        for index, rule in enumerate(self._failures):
            if index not in self._used_rules and rule.matches(request):
                if rule.once:
                    self._used_rules.add(index)
                return rule
        return None

    def _retry_after(self, tokens_used: int, now: Fraction) -> int | None:
        costs = [(bucket, cost) for bucket, cost in zip(self._buckets, (tokens_used, 1))
                 if bucket is not None]
        delay = max((bucket.wait(cost, now) for bucket, cost in costs), default=0)
        if delay:
            return max(1, math.ceil(delay))
        for bucket, cost in costs:
            bucket.available -= cost
        return None

    def __call__(
        self, *, url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float
    ) -> HttpResponse:
        endpoint = urlsplit(url).path
        contextual = endpoint == "/v1/contextualizedembeddings"
        if contextual:
            groups = payload["inputs"]
        elif endpoint == "/v1/embeddings":
            groups = [[text] for text in payload["input"]]
        else:
            raise ValueError(f"unsupported Voyage stub endpoint: {endpoint}")
        dimension = int(payload.get("output_dimension", 1024))
        if dimension < 1:
            raise ValueError("output_dimension must be positive")
        texts = [text for group in groups for text in group]
        group_tokens = [sum(map(self.count_tokens, group)) for group in groups]
        total_tokens = sum(group_tokens)
        hashes = tuple(hashlib.sha256(text.encode()).hexdigest()[:12] for text in texts)

        with self._lock:
            now = self._clock()
            self.counters.requests += 1
            request = VoyageRequest(self.counters.requests, endpoint, payload)
            retry_after = None
            error = None
            if self._cap_violation(request, group_tokens, len(texts)):
                self.counters.cap_violations += 1
                status = 400
            elif (rule := self._match_failure(request)) is not None:
                self.counters.injected_failures += 1
                if isinstance(rule.outcome, int):
                    status = rule.outcome
                    if status == 429:
                        retry_after = rule.retry_after
                else:
                    status, error = None, rule.outcome
            else:
                retry_after = self._retry_after(total_tokens, Fraction(str(now)))
                status = 429 if retry_after is not None else 200

            self.counters.successes += status == 200
            self.counters.bad_requests += status == 400
            self.counters.rate_limited += status == 429
            record = RequestRecord(
                sequence=request.sequence, time=now, endpoint=endpoint, model=payload["model"],
                inner_lists=len(groups) if contextual else 0, chunks=len(texts), tokens=total_tokens,
                status=status, retry_after=retry_after, text_hashes=hashes,
                transport_error=error.__name__ if error is not None else None,
            )
            self.log.append(record)
            if self._log_path is not None:
                with self._log_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(asdict(record)) + "\n")

        if error is not None:
            raise error("synthetic Voyage transport failure")
        if status != 200:
            response_headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
            return HttpResponse(status, response_headers, b'{"detail":"synthetic Voyage rejection"}')

        def rows(group: Sequence[str]) -> list[dict[str, Any]]:
            return [{"index": index, "embedding": _vector(text, dimension)}
                    for index, text in enumerate(group)]

        data = ([{"index": index, "data": rows(group)} for index, group in enumerate(groups)]
                if contextual else rows(texts))
        body = json.dumps({"data": data, "usage": {"total_tokens": total_tokens}})
        return HttpResponse(200, {}, body.encode())
