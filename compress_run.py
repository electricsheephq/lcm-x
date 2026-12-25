"""Ownership of the store-ID map used by compaction and its temporary readers."""

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CompressRun:
    """The active map. compress() scopes its pass-level replacements to the pass (#2344); other replacements are temporary scopes."""

    store_ids_by_message_id: dict[int, int] = field(default_factory=dict)
    # What the pass read of the summaries' rows: (store, highest node id, nodes up to it, one mark per store id).
    # Replaced as a whole, never changed in place; dropped at the end of the pass.
    covered_rows: Optional[tuple[Any, int, int, bytearray]] = None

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
