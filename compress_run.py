"""Ownership of the store-ID map used by compaction and its temporary readers."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


# As with the coverage walk, only this compression may use the identities of its working copies.
_CLIENT_SPANS = ContextVar("client_spans", default=None)


def client_spans(engine):
    scope = _CLIENT_SPANS.get()
    return scope[1] if scope is not None and scope[0] is engine else None


@dataclass
class CompressRun:
    """The active map. compress() scopes its pass-level replacements to the pass (#2344); other replacements are temporary scopes."""

    store_ids_by_message_id: dict[int, int] = field(default_factory=dict)

    def preserve_store_ids(self) -> AbstractContextManager[None]:
        """Capture now, then restore around the caller's existing protected body.

        Map construction stays before entry, just as it preceded the old try.
        A construction failure therefore never enters the restoration boundary.
        """
        previous = self.store_ids_by_message_id

        @contextmanager
        def scope() -> Iterator[None]:
            try:
                yield
            finally:
                self.store_ids_by_message_id = previous

        return scope()
