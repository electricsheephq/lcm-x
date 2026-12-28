"""Shared retrieval plumbing for LCM search tools.

This module factors the retrieval/fusion core out of ``tools.py`` so that
``lcm_grep`` and ``lcm_recall`` share retrieval and ranking helpers instead of
duplicating ranking logic. Everything here is a pure move from ``tools.py`` —
callers keep their existing contracts, guards, and error strings; only the
plumbing relocated.

Guards (role/time/conversation/scope/content_scope degrade matrix) intentionally
stay in ``tools.py``: they are contract, not plumbing. So do the bounded worker /
deadline machinery (``_run_within_deadline`` and its semaphores) and the
provider-resolution / query-embedding steps, because their module-level names are
monkeypatched through the ``tools`` namespace and the semaphore default binding is
lexical to that module.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, TYPE_CHECKING

from .head_copy import _could_be_head_copy, known_head_copy_ids
from .message_content import normalize_content_value

if TYPE_CHECKING:
    from .engine import LCMEngine


# -- Pooled VectorStore instances -------------------------------------------
# run_knn / run_chunk_knn used to build a fresh VectorStore per call and close()
# it in a finally, which cleared both matrix caches every time -- the "cache"
# never survived the single call that built it, so back-to-back identical recalls
# re-paid the full candidate-load + matmul (F2-matrix-cache-never-persists). We
# now keep a small LRU pool of long-lived stores keyed by (db_path, scan_rows).
# The per-identity/data_version cache keys already invalidate on any committed
# write (the durable data_version counter is bumped inside every vector write),
# so a pooled store observes cross-process writes and never serves stale vectors.
_POOL_MAX_PATHS = 2
_pool_lock = threading.Lock()
# Entries track reservations under _pool_lock, including callers awaiting "lock".
# Unowned engines keep (db_path, scan_rows) keys in _vector_store_pool; engines
# owned by a live EngineUnloadGroup pool in _owned_vector_store_pool keyed by
# (owner_key, db_path, scan_rows) so concurrent registrations never collide and
# plugin unload closes only its own pooled stores.
_vector_store_pool: "OrderedDict[tuple[str, int], dict[str, Any]]" = OrderedDict()
_owned_vector_store_pool: "OrderedDict[tuple[int, str, int], dict[str, Any]]" = OrderedDict()
_retired_vector_map: dict[int, dict[str, Any]] = {}


def _store_resolved_db_path(store: Any) -> Path:
    """Return the fixed open-time database path for ``store`` so ``os.chdir`` cannot redirect reads."""
    raw = getattr(store, "db_path", "")
    if str(raw) == ":memory:":
        return Path(":memory:")
    db_identity = getattr(store, "db_identity", None)
    if db_identity and not str(db_identity).startswith(":memory:"):
        return Path(db_identity)
    try:
        return Path(raw).resolve()
    except (OSError, RuntimeError, ValueError):
        return Path(raw)


def _close_retired_vector_store(entry: dict[str, Any], *, checkpoint_wait: float | None = None) -> None:
    """Close a retired VectorStore outside ``_pool_lock`` and signal completion."""
    from .vector_store import _bounded_vector_close

    store = entry["store"]
    try:
        with _bounded_vector_close(checkpoint_wait):
            store.close()
    except Exception:  # pragma: no cover - defensive
        pass
    finally:
        with _pool_lock:
            _retired_vector_map.pop(id(entry), None)
        closed_event = entry.get("closed_event")
        if closed_event is not None:
            closed_event.set()


def _retire_vector_store(entry: dict[str, Any], *, close_deadline: float | None = None) -> dict[str, Any] | None:
    """Called under _pool_lock; return ``entry`` when caller must close it outside the lock."""
    entry["retired"] = True
    if close_deadline is not None:
        existing_deadline = entry.get("close_deadline")
        entry["close_deadline"] = (
            close_deadline
            if existing_deadline is None
            else min(existing_deadline, close_deadline)
        )
    _retired_vector_map[id(entry)] = entry
    if entry["users"] == 0 and not entry.get("closing_started"):
        entry["closing_started"] = True
        return entry
    return None


@contextmanager
def _vector_store_lease(entry: dict[str, Any]) -> Iterator[None]:
    """Serialize the query and release its already-reserved store in all cases."""
    try:
        with entry["lock"]:
            yield
    finally:
        to_close: dict[str, Any] | None = None
        with _pool_lock:
            entry["users"] -= 1
            if entry["retired"]:
                to_close = _retire_vector_store(entry)
        if to_close is not None:
            close_deadline = to_close.get("close_deadline")
            wait = None if close_deadline is None else max(0.0, close_deadline - time.monotonic())
            _close_retired_vector_store(to_close, checkpoint_wait=wait)


def _reset_vector_store_pool() -> None:
    """Drop all pooled stores, deferring borrowed stores' close until release."""
    to_close: list[dict[str, Any]] = []
    with _pool_lock:
        while _vector_store_pool:
            _, entry = _vector_store_pool.popitem()
            ready = _retire_vector_store(entry)
            if ready is not None:
                to_close.append(ready)
        while _owned_vector_store_pool:
            _, entry = _owned_vector_store_pool.popitem()
            ready = _retire_vector_store(entry)
            if ready is not None:
                to_close.append(ready)
    for entry in to_close:
        _close_retired_vector_store(entry)


def retire_vector_stores_for_owner(owner: object, *, timeout: float = 0.0) -> bool:
    """Close pooled VectorStores owned by ``owner`` and wait up to ``timeout`` for active/mid-close entries."""
    owner_key = id(owner)
    deadline = time.monotonic() + max(0.0, float(timeout))
    to_close: list[dict[str, Any]] = []
    # _pool_lock only guards in-memory map mutations (construction and close run outside),
    # so always acquire it to guarantee no owned entry is stranded on a zero/tight budget.
    with _pool_lock:
        matching_keys = [
            key for key in _owned_vector_store_pool
            if key[0] == owner_key
        ]
        for key in matching_keys:
            entry = _owned_vector_store_pool.pop(key)
            ready = _retire_vector_store(entry, close_deadline=deadline)
            if ready is not None:
                to_close.append(ready)
        closing_ids = {id(entry) for entry in to_close}
        wait_events = []
        for entry in _retired_vector_map.values():
            if entry.get("owner_key") == owner_key and id(entry) not in closing_ids:
                existing_deadline = entry.get("close_deadline")
                entry["close_deadline"] = (
                    deadline
                    if existing_deadline is None
                    else min(existing_deadline, deadline)
                )
                if entry.get("closed_event") is not None:
                    wait_events.append(entry["closed_event"])
    for entry in to_close:
        _close_retired_vector_store(entry, checkpoint_wait=max(0.0, deadline - time.monotonic()))
    for event in wait_events:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return all(wait_event.is_set() for wait_event in wait_events)
        if not event.wait(remaining):
            return False
    return True


def _acquire_vector_store(
    engine: "LCMEngine", *, vector_store_cls: Any, scan_rows: int | None
) -> tuple[Any, Any, bool]:
    """Return ``(store, per_store_guard_or_None, is_transient)``.

    Only the genuine pooling-capable store (``_supports_pooling``) is pooled so
    its matrix caches survive across calls; injected test doubles are constructed
    transiently and the caller closes them. The pool is an LRU bounded to
    ``_POOL_MAX_PATHS`` keys. Evicted stores close once all
    reservations are released. The returned guard MUST be entered once around
    the query: it holds the per-store lock and releases the reservation on exit.
    Reservations protect callers even before they enter the guard.
    """
    from .engine_registry import EngineUnloadGroup

    resolved_scan = int(scan_rows) if scan_rows is not None else -1
    owner = EngineUnloadGroup.for_engine(engine)
    owner_key = id(owner) if owner is not None else None
    ephemeral = bool(getattr(engine, "_ephemeral_connections", False)) or (
        owner is not None and owner.closing.is_set()
    )
    resolved_db_path = _store_resolved_db_path(engine._store)
    pool: Any = _owned_vector_store_pool if owner_key is not None else _vector_store_pool
    key: Any = (
        (owner_key, str(resolved_db_path), resolved_scan)
        if owner_key is not None
        else (str(resolved_db_path), resolved_scan)
    )
    event_time_dates = engine._config.event_time_dates
    if not ephemeral:
        with _pool_lock:
            entry = pool.get(key)
            if entry is not None and entry["event_time_dates"] == event_time_dates:
                pool.move_to_end(key)
                entry["users"] += 1
                return entry["store"], _vector_store_lease(entry), False

    # Construct outside _pool_lock so SQLite contention during open/init never blocks unload retirement.
    store = vector_store_cls(
        resolved_db_path, config=engine._config, bounded_scan_rows=scan_rows
    )
    if (
        ephemeral
        or not getattr(vector_store_cls, "_supports_pooling", False)
        or (owner is not None and owner.closing.is_set())
    ):
        return store, None, True  # transient: caller closes it

    to_close: list[dict[str, Any]] = []
    redundant_store: Any = None
    with _pool_lock:
        if owner is not None and owner.closing.is_set():
            return store, None, True
        entry = pool.get(key)
        if entry is not None and entry["event_time_dates"] == event_time_dates:
            pool.move_to_end(key)
            entry["users"] += 1
            winning_store = entry["store"]
            lease = _vector_store_lease(entry)
            redundant_store = store
        else:
            if entry is not None:
                pool.pop(key)
                ready = _retire_vector_store(entry)
                if ready is not None:
                    to_close.append(ready)
            entry = {
                "store": store,
                "lock": threading.RLock(),
                "users": 1,
                "retired": False,
                "closing_started": False,
                "event_time_dates": event_time_dates,
                "owner_key": owner_key,
                "closed_event": threading.Event(),
            }
            pool[key] = entry
            if owner_key is None:
                while len(_vector_store_pool) > _POOL_MAX_PATHS:
                    _, evicted = _vector_store_pool.popitem(last=False)
                    ready = _retire_vector_store(evicted)
                    if ready is not None:
                        to_close.append(ready)
            else:
                owner_keys = [k for k in _owned_vector_store_pool if k[0] == owner_key]
                while len(owner_keys) > _POOL_MAX_PATHS:
                    evict_key = owner_keys.pop(0)
                    evicted = _owned_vector_store_pool.pop(evict_key)
                    ready = _retire_vector_store(evicted)
                    if ready is not None:
                        to_close.append(ready)
                while len(_owned_vector_store_pool) > max(_POOL_MAX_PATHS * 4, 16):
                    _, evicted = _owned_vector_store_pool.popitem(last=False)
                    ready = _retire_vector_store(evicted)
                    if ready is not None:
                        to_close.append(ready)
            winning_store = store
            lease = _vector_store_lease(entry)
    if redundant_store is not None:
        try:
            redundant_store.close()
        except Exception:
            pass
    for retired in to_close:
        _close_retired_vector_store(retired)
    return winning_store, lease, False


def _run_pooled_knn(
    engine: "LCMEngine",
    *,
    vector_store_cls: Any,
    scan_rows: int | None,
    deadline: float,
    query: Any,
) -> Any:
    """Run ``query(store)`` on a pooled/transient store under its deadline guard.

    The per-call progress handler is installed for this deadline and cleared in a
    finally so a pooled connection never carries a stale/expired deadline into the
    next caller.
    """
    store, store_lock, transient = _acquire_vector_store(
        engine, vector_store_cls=vector_store_cls, scan_rows=scan_rows
    )
    try:
        with (store_lock if store_lock is not None else nullcontext()):
            vector_conn = getattr(store, "_conn", None)
            if vector_conn is not None:
                vector_conn.set_progress_handler(
                    lambda: 1 if time.monotonic() >= deadline else 0, 1000
                )
            try:
                if time.monotonic() >= deadline:
                    raise TimeoutError("semantic vector search deadline exhausted")
                return query(store)
            finally:
                if vector_conn is not None:
                    vector_conn.set_progress_handler(None, 1000)
    finally:
        if transient:
            store.close()


def _lcm_grep_confidence(score: float) -> str:
    if score >= 0.65:
        return "high"
    if score >= 0.5:
        return "medium"
    if score >= 0.35:
        return "low"
    return "noise"


def _lcm_grep_deadline_error(mode: str, stage: str) -> dict[str, Any]:
    return {
        "error": "lcm_grep request deadline exceeded",
        "mode": mode,
        "timeout": True,
        "timeout_stage": stage,
    }


# How the ``incomplete`` sentence names each search.
_SEARCH_NAMES = {
    "fts": "the search by words",
    "summary": "the search by meaning over summaries",
    "chunk": "the search by meaning over messages",
}


def incomplete_sentence(finished: list[str], cut: list[str]) -> str | None:
    """Say in words which searches finished and which were cut off.

    Every tool whose search can be cut puts this under ``incomplete``, the
    first key of its answer. ``None`` when nothing was cut. Both lists take the
    keys of ``_SEARCH_NAMES``; any other text is used as it is.
    """
    if not cut:
        return None
    if not finished:
        return "nothing was searched to the end; no result here does not mean there is none. Ask once more."
    done, missed = (" and ".join(_SEARCH_NAMES.get(name, name) for name in names) for names in (finished, cut))
    return (f"only {done} finished; {missed} {'were' if len(cut) > 1 else 'was'} cut off. "
            "A missing result does not mean there is none.")


def lead_with_incomplete(payload: dict[str, Any], sentence: str | None) -> dict[str, Any]:
    """Put ``incomplete`` first; an answer without a cut search stays as it is."""
    return {"incomplete": sentence, **payload} if sentence else payload


def indexed_sentence(reached: int, total: int) -> str:
    """Say how far the search by meaning reaches while the local index is still being built."""
    return f"search by meaning covers {reached:,} of {total:,} messages so far"


def _shape_message_hit(
    hit: Dict[str, Any],
    *,
    current_session_id: str | None,
    has_current_session: bool,
) -> dict[str, Any]:
    """Shape a raw MessageStore hit into an lcm_grep result row."""
    timestamp_value = hit.get("timestamp", 0) or 0
    result = {
        "type": "message",
        "depth": "raw",
        "store_id": hit["store_id"],
        "session_id": hit["session_id"],
        "source": hit.get("source") or "",
        "conversation_id": hit.get("conversation_id") or "",
        "role": hit["role"],
        "timestamp": timestamp_value,
        "snippet": hit.get("snippet", hit.get("content", "")[:200]),
        "from_current_session": has_current_session
        and hit["session_id"] == current_session_id,
        "_sort_ts": hit.get("_duplicate_rank_hit", hit).get("timestamp", 0) or 0,
        "_sort_rank": hit.get("_duplicate_rank_hit", hit).get("search_rank"),
        "_sort_directness": hit.get("_duplicate_rank_hit", hit).get("_directness_score") or 0.0,
    }
    if hit.get("duplicate_store_ids"):
        result["duplicate_store_ids"] = hit["duplicate_store_ids"]
    return result


def _shape_summary_hit(node: Any) -> dict[str, Any]:
    """Shape a SummaryDAG node hit into an lcm_grep result row."""
    return {
        "type": "summary",
        "depth": f"d{node.depth}",
        "node_id": node.node_id,
        "session_id": node.session_id,
        "snippet": node.summary[:300],
        "token_count": node.token_count,
        "expand_hint": node.expand_hint,
        "earliest_at": node.earliest_at,
        "latest_at": node.latest_at,
        "from_current_session": True,
        "_sort_ts": node.latest_at or node.created_at,
        "_sort_rank": node.search_rank,
        "_sort_directness": node.search_directness or 0.0,
    }


def _resolve_semantic_conversation_scope(
    engine: "LCMEngine",
    *,
    search_session_id: str | None,
    conversation_id: str | None,
) -> list[str] | None:
    """Resolve the conversation filter to the session_ids KNN should allow.

    Summaries are keyed by session_id, so a message-level ``conversation_id`` is
    enforced by resolving it to the sessions that carry it (intersected with the
    active scope). Returns ``None`` for "no session constraint", or a possibly
    empty list when a conversation matches no sessions (which then degrades).
    """
    if not conversation_id:
        return [search_session_id] if search_session_id is not None else None
    try:
        rows = engine._store.connection.execute(
            "SELECT DISTINCT session_id FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchall()
        conv_sessions = {str(row[0]) for row in rows if row and row[0] is not None}
    except Exception:  # pragma: no cover - defensive; degrade on any store error
        conv_sessions = set()
    if search_session_id is not None:
        return sorted(conv_sessions & {search_session_id})
    return sorted(conv_sessions)


def run_knn(
    engine: "LCMEngine",
    *,
    query_vector: list[float],
    provider: Any,
    knn_limit: int,
    deadline: float,
    since: float | None,
    until: float | None,
    conversation_ids: list[str] | None,
    source: str | None,
    vector_store_cls: Any,
    scan_rows: int | None = None,
    full_scan: bool = False,
    scan_max_rows: int = 0,
    scan_budget_s: float = 0.0,
) -> Any:
    """Run the vector KNN query inside the operation's absolute deadline.

    ``vector_store_cls`` is injected so callers (and their tests) keep resolving
    the VectorStore binding through the ``tools`` module namespace. ``scan_rows``
    overrides the candidate-scan bound when set (``None`` keeps the configured
    ``embedding_bounded_scan_rows`` — the lcm_grep contract is unchanged); a
    cross-conversation caller passes a larger bound so "all time" is real.
    ``full_scan`` turns that bound into a per-batch size and covers the whole
    corpus (the lcm_recall contract), optionally capped by ``scan_max_rows`` /
    ``scan_budget_s`` — both 0 (no early stop) by default.
    """
    if time.monotonic() >= deadline:
        raise TimeoutError("semantic vector search deadline exhausted")
    return _run_pooled_knn(
        engine,
        vector_store_cls=vector_store_cls,
        scan_rows=scan_rows,
        deadline=deadline,
        query=lambda store: store.knn(
            query_vector,
            k=knn_limit,
            model=provider.model_id,
            provider=provider.provider_id,
            revision_suffix=getattr(provider, "identity_revision_suffix", ""),
            since=since,
            until=until,
            conversation_ids=conversation_ids,
            source=source,
            full_scan=full_scan,
            scan_max_rows=scan_max_rows,
            scan_budget_s=scan_budget_s,
            deadline=deadline,
        ),
    )


def run_chunk_knn(
    engine: "LCMEngine",
    *,
    query_vector: list[float],
    provider: Any,
    knn_limit: int,
    deadline: float,
    since: float | None,
    until: float | None,
    conversation_ids: list[str] | None,
    source: str | None,
    vector_store_cls: Any,
    scan_rows: int | None = None,
    full_scan: bool = False,
    scan_max_rows: int = 0,
    scan_budget_s: float = 0.0,
) -> Any:
    """Run the chunk-corpus KNN query inside the operation's absolute deadline.

    Mirrors ``run_knn`` for the second (chunk) corpus: the same injected
    ``vector_store_cls`` binding, ``scan_rows`` candidate-bound override, the
    same ``full_scan`` batching, and progress-handler deadline guard, calling
    ``knn_chunks`` instead of ``knn``. Returns the store's coverage contract
    (full|bounded|none) so the caller degrades identically to the summary arm.
    """
    if time.monotonic() >= deadline:
        raise TimeoutError("chunk vector search deadline exhausted")
    return _run_pooled_knn(
        engine,
        vector_store_cls=vector_store_cls,
        scan_rows=scan_rows,
        deadline=deadline,
        query=lambda store: store.knn_chunks(
            query_vector,
            k=knn_limit,
            model=provider.model_id,
            provider=provider.provider_id,
            revision_suffix=getattr(provider, "identity_revision_suffix", ""),
            since=since,
            until=until,
            conversation_ids=conversation_ids,
            source=source,
            full_scan=full_scan,
            scan_max_rows=scan_max_rows,
            scan_budget_s=scan_budget_s,
            deadline=deadline,
        ),
    )


def hydrate_chunk_hits(
    engine: "LCMEngine",
    *,
    ranked_rows: list[Any],
    knn_limit: int,
    deadline: float,
    snippet_chars: int,
) -> list[tuple[dict[str, Any], float]]:
    """Resolve ranked chunk ids to message-excerpt hits on a read-only connection.

    A chunk id is ``store_id:chunk_index``; ``lcm_chunk_meta`` carries the span
    (char_start/char_end) and the raw ``messages`` row supplies session/time and
    the verbatim excerpt. Each hit maps 1:1 to
    ``lcm_expand(store_id=..., content_offset=char_start)`` and is keyed by
    ``store_id`` so RRF fuses it against an FTS raw hit for the same message.
    """
    conn: sqlite3.Connection | None = None

    def require_remaining(stage: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"chunk result hydration deadline exhausted before {stage}"
            )
        return remaining

    try:
        require_remaining("database path resolution")
        db_path = _store_resolved_db_path(engine._store)
        uri = f"{db_path.as_uri()}?mode=ro"
        require_remaining("database connection")
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=max(0.001, require_remaining("database connection")),
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() >= deadline else 0,
            1000,
        )
        # Rank-ordered chunk ids (bounded to knn_limit), then ONE batched JOIN
        # instead of a SELECT per hit (F4-chunk-hydrate-n-plus-1).
        ordered_ids: list[str] = []
        scores: dict[str, float] = {}
        for chunk_id, score, kind in ranked_rows:
            if kind != "chunk":
                continue
            cid = str(chunk_id)
            if cid in scores:
                continue
            ordered_ids.append(cid)
            scores[cid] = float(score)
            if len(ordered_ids) >= knn_limit:
                break
        if not ordered_ids:
            return []
        conn.execute("BEGIN")
        rows_by_id: dict[str, sqlite3.Row] = {}
        # Chunk in bounded batches so the IN(...) placeholder list stays well
        # under SQLite's variable limit even for a large knn_limit.
        batch_size = 500
        for start in range(0, len(ordered_ids), batch_size):
            require_remaining("chunk lookup")
            batch = ordered_ids[start:start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            for row in conn.execute(
                f"""
                SELECT cm.chunk_id, cm.store_id, cm.chunk_index, cm.char_start,
                       cm.char_end, m.session_id, m.source, m.role, m.timestamp,
                       m.content
                FROM lcm_chunk_meta cm
                JOIN messages m ON m.store_id = cm.store_id
                WHERE cm.chunk_id IN ({placeholders}) AND cm.archived = 0
                """,
                batch,
            ):
                rows_by_id.setdefault(str(row["chunk_id"]), row)
        hydrated: list[tuple[dict[str, Any], float]] = []
        candidate_ids = sorted({
            int(row["store_id"]) for row in rows_by_id.values() if _could_be_head_copy(row["role"], row["content"])
        })
        copies = known_head_copy_ids(conn, store_ids=candidate_ids)
        for cid in ordered_ids:  # preserve KNN rank order
            row = rows_by_id.get(cid)
            if row is None or row["store_id"] in copies:
                continue
            content = str(row["content"] or "")
            char_start = int(row["char_start"])
            char_end = int(row["char_end"])
            excerpt = content[char_start:char_end]
            hit = {
                "kind": "message_excerpt",
                "store_id": int(row["store_id"]),
                "session_id": row["session_id"],
                "source": row["source"] or "",
                "role": row["role"],
                "timestamp": row["timestamp"] or 0,
                "chunk_span": {
                    "chunk_index": int(row["chunk_index"]),
                    "char_start": char_start,
                    "char_end": char_end,
                },
                "content_offset": char_start,
                "snippet": excerpt[:snippet_chars],
            }
            hydrated.append((hit, scores[cid]))
        return hydrated
    finally:
        if conn is not None:
            conn.close()


def hydrate_semantic_nodes(
    engine: "LCMEngine",
    *,
    ranked_rows: list[Any],
    knn_limit: int,
    deadline: float,
) -> list[tuple[Any, float]]:
    """Hydrate ranked vector hits into summary nodes on a read-only connection."""
    conn: sqlite3.Connection | None = None

    def require_remaining(stage: str) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"semantic result hydration deadline exhausted before {stage}"
            )
        return remaining

    try:
        require_remaining("database path resolution")
        db_path = _store_resolved_db_path(engine._store).resolve()
        require_remaining("database path resolution")
        uri = f"{db_path.as_uri()}?mode=ro"
        require_remaining("database URI construction")
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=max(0.001, require_remaining("database connection")),
        )
        require_remaining("database connection")
        conn.row_factory = sqlite3.Row
        require_remaining("connection setup")
        conn.execute("PRAGMA query_only=ON")
        require_remaining("connection setup")
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() >= deadline else 0,
            1000,
        )
        require_remaining("DAG setup")
        read_dag = copy.copy(engine._dag)
        read_dag._conn = conn
        read_dag._db_lock = threading.RLock()
        require_remaining("DAG setup")
        hydrated: list[tuple[Any, float]] = []
        for embedded_id, score, kind in ranked_rows:
            require_remaining("node lookup")
            if kind != "summary":
                continue
            try:
                node_id = int(embedded_id)
            except (TypeError, ValueError):
                continue
            require_remaining("node lookup")
            node = read_dag.get_node(node_id)
            require_remaining("node lookup")
            if node is not None:
                hydrated.append((node, float(score)))
            if len(hydrated) >= knn_limit:
                break
        return hydrated
    finally:
        if conn is not None:
            conn.close()


def _hit_identity(hit: dict[str, Any]) -> tuple[str, Any]:
    if hit.get("node_id") is not None:
        return ("node", hit.get("node_id"))
    return ("message", hit.get("store_id"))


@dataclass
class RecallCopyFamilies:
    # None means the lookup was unavailable. An empty mapping is a successful read.
    canonical: dict[int, int] | None = None
    occurrences: dict[int, tuple[int, int, float | None]] = field(default_factory=dict)
    grouped: int = 0


def _union_recall_copy_groups(
    entries: list[dict[str, Any]], rows: dict[int, dict[str, Any]],
    groups: dict[tuple, list[dict[str, Any]]], positions: dict[int, int],
    marked: dict[int, int],
) -> list[list[dict[str, Any]]]:
    """Connect ordinary replay groups and marked families by fused position."""
    parents = list(range(len(entries)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        parents[root(second)] = root(first)

    first_by_family: dict[int, int] = {}
    for index, family_id in marked.items():
        union(first_by_family.setdefault(family_id, index), index)

    for members in groups.values():
        if len(members) < 2:
            continue
        # As in off mode, the entire content group must share one host time.
        first, *rest = members
        observed_at = rows[first["hit"]["store_id"]]["observed_at"]
        if all(rows[member["hit"]["store_id"]]["observed_at"] == observed_at for member in rest):
            for member in rest:
                union(positions[id(first)], positions[id(member)])

    combined: dict[int, list[dict[str, Any]]] = {}
    for index, entry in enumerate(entries):
        combined.setdefault(root(index), []).append(entry)
    return list(combined.values())


def collapse_duplicate_candidates(
    entries: list[dict[str, Any]], rows: dict[int, dict[str, Any]],
    *, copy_families: RecallCopyFamilies | None = None,
) -> list[dict[str, Any]]:
    """Group exact message copies before delivery quotas, without changing rows.

    Keep the group's first ranked position and best-ranked representation,
    maximum fused score and union of best arm ranks. Missing source identity
    degrades to ungrouped delivery. A lone member still carries its marked
    family's occurrence metadata.
    """
    canonical = (copy_families.canonical or {}) if copy_families is not None else {}
    family_ids = copy_families.occurrences if copy_families is not None else ()
    groups: dict[tuple, list[dict[str, Any]]] = {}
    marked: dict[int, int] = {}
    for index, entry in enumerate(entries):
        hit = entry["hit"]
        store_id = hit.get("store_id")
        row = rows.get(store_id)
        key: tuple = ("ungrouped", index)
        is_message = hit.get("kind", hit.get("type")) != "summary" and hit.get("node_id") is None
        family_id = canonical.get(store_id, store_id)
        if is_message and family_id in family_ids:
            marked[index] = family_id
        if (
            is_message and row is not None
            and row.get("session_id")
            and row.get("role")
            and isinstance(row.get("content"), str)
            # Content alone cannot distinguish replay from real repetition.
            # Unstamped occurrences retain their own delivery identity.
            and row.get("observed_at") is not None
        ):
            key = (
                "message", row["session_id"], row.get("conversation_id") or "",
                row["role"], row.get("tool_call_id") or "", row.get("tool_name") or "",
                row.get("source") or "",
                json.dumps(row.get("tool_calls"), sort_keys=True),
                hashlib.sha256(row["content"].encode("utf-8")).digest(),
            )
        groups.setdefault(key, []).append(entry)
    positions = {id(entry): index for index, entry in enumerate(entries)}
    grouped_members = (
        _union_recall_copy_groups(entries, rows, groups, positions, marked)
        if marked else groups.values()
    )
    output = []
    for members in grouped_members:
        representative = members[0]
        member_families = {
            marked[positions[id(member)]] for member in members if positions[id(member)] in marked
        } if marked else None
        if not member_families:
            observed_ats = {
                rows.get(member["hit"].get("store_id"), {}).get("observed_at")
                for member in members
            } - {None}
            if len(observed_ats) > 1:
                output.extend((positions[id(member)], member) for member in members)
                continue
            if len(members) == 1:
                output.append((positions[id(representative)], representative))
                continue

        entry = {**representative, "hit": dict(representative["hit"]), "ranks": {}}
        if member_families and copy_families is not None:
            copy_families.grouped += len(members) - 1
            occurrences = [copy_families.occurrences[family_id] for family_id in member_families]
            ranking_occurrences = [(timestamp, store_id) for _, store_id, timestamp in occurrences]
            ranking_occurrences.extend(
                (member["hit"].get("timestamp"), member["hit"]["store_id"])
                for member in members
            )
            ranked = max(
                (pair for pair in ranking_occurrences if isinstance(pair[0], (int, float))),
                default=None,
            )
            if ranked is None:
                # With no usable time, keep the existing marked-copy receipt and prior.
                _, latest_id, latest_timestamp = max(occurrences, key=lambda occurrence: occurrence[1])
                entry["_prior_timestamp"] = 0
            else:
                latest_timestamp, latest_id = ranked
                entry["_prior_timestamp"] = latest_timestamp
            entry["hit"]["copy_occurrences"] = {
                "count": sum(count for count, _, _ in occurrences),
                "latest_store_id": latest_id,
                "latest_timestamp": latest_timestamp,
            }
        entry["_rank_hit"] = members[0]["hit"]
        # Full content is identical, so another copy's verified excerpt can
        # cite the representative row too, including past the hydration cap.
        entry["_alternates"] = [
            hit for member in members
            for hit in [member["hit"], *member.get("_alternates", [])]
            if hit is not representative["hit"]
        ]
        ids = set()
        for member in members:
            ids.add(int(member["hit"]["store_id"]))
            ids.update(member["hit"].get("duplicate_store_ids", []))
            for arm, rank in member["ranks"].items():
                entry["ranks"][arm] = min(rank, entry["ranks"].get(arm, rank))
        ids.discard(int(entry["hit"]["store_id"]))
        if ids:
            entry["hit"]["duplicate_store_ids"] = sorted(ids)
        entry["rrf_score"] = max(member["rrf_score"] for member in members)
        output.append((positions[id(members[0])], entry))
    return [entry for _, entry in sorted(output, key=lambda item: item[0])]


def collapse_duplicate_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use already-loaded full MessageStore search rows for grep grouping."""
    rows = {hit["store_id"]: hit for hit in hits}
    entries = [{"hit": hit, "rrf_score": 0.0, "ranks": {}} for hit in hits]
    return [
        {**entry["hit"], "_duplicate_rank_hit": entry.get("_rank_hit", entry["hit"])}
        for entry in collapse_duplicate_candidates(entries, rows)
    ]


def duplicate_identity_rows(
    engine: "LCMEngine", entries: list[dict[str, Any]], *, deadline: float,
    copy_families: RecallCopyFamilies | None = None,
    time_from: float | None = None, time_to: float | None = None,
) -> dict[int, dict[str, Any]]:
    """Read full identity and optional marker metadata in bounded batches."""
    ids = list(dict.fromkeys(
        entry["hit"]["store_id"] for entry in entries
        if entry["hit"].get("kind") != "summary"
        and entry["hit"].get("store_id") is not None
    ))
    if not ids:
        if (copy_families is not None and engine._store.connection is not None
                and time.monotonic() < deadline):
            copy_families.canonical = {}
        return {}
    if time.monotonic() >= deadline:
        return {}
    conn = None
    try:
        uri = f"{_store_resolved_db_path(engine._store).as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=max(0.001, deadline - time.monotonic()))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        read_deadline = deadline
        conn.set_progress_handler(lambda: int(time.monotonic() >= read_deadline), 1000)
        placeholders = ",".join("?" for _ in ids)
        rows = conn.execute(
            "SELECT store_id, session_id, conversation_id, role, tool_call_id, tool_name, source, tool_calls, content, observed_at "
            f"FROM messages WHERE store_id IN ({placeholders})", ids,
        ).fetchall()
        if time.monotonic() >= deadline:
            return {}
        identities = {int(row["store_id"]): dict(row) for row in rows}
        if copy_families is not None and engine._store.connection is not None:
            message_ids = [entry["hit"]["store_id"] for entry in entries
                           if entry["hit"].get("kind", entry["hit"].get("type")) != "summary"
                           and entry["hit"].get("node_id") is None
                           and entry["hit"].get("store_id") in identities]
            # Give the optional lookup half the remaining budget and leave
            # the rest for normal delivery.
            started = time.monotonic()
            busy_ms = int((deadline - started) * 500)
            if busy_ms > 0:
                read_deadline = started + busy_ms / 1000
                _read_recall_copy_families(
                    conn, message_ids, copy_families, deadline=read_deadline, busy_ms=busy_ms,
                    time_from=time_from, time_to=time_to,
                    event_time_dates=engine._config.event_time_dates,
                )
        return identities
    except (sqlite3.Error, OSError):
        # A failed identity read must never hide a potentially distinct row.
        return {}
    finally:
        if conn is not None:
            conn.close()


def _read_recall_copy_families(
    conn: sqlite3.Connection, ids: list[int], families: RecallCopyFamilies,
    *, deadline: float, busy_ms: int, event_time_dates: bool,
    time_from: float | None = None, time_to: float | None = None,
) -> None:
    from . import message_copy
    from .store import message_copy_table_exists

    try:
        if time.monotonic() >= deadline:
            return
        # Keep the canonical and occurrence reads on one snapshot.
        conn.execute(f"PRAGMA busy_timeout={busy_ms}")
        conn.execute("BEGIN")
        canonical = message_copy.canonical_of(conn, ids)
        if time.monotonic() >= deadline:
            return
        # An empty mapping also represents a missing table.
        if not canonical and not message_copy_table_exists(conn):
            return
        kept_ids = set(canonical.values())
        # A kept row can be the only candidate from its family.
        lookup_ids = kept_ids | (set(ids) - canonical.keys())
        if not lookup_ids:
            occurrences = {}
        elif time_from is None and time_to is None:
            occurrences = message_copy.copy_occurrences(conn, lookup_ids)
        else:
            occurrences = _bounded_copy_occurrences(
                conn, lookup_ids, time_from, time_to, event_time_dates=event_time_dates,
            )
        if time.monotonic() < deadline and kept_ids <= occurrences.keys():
            families.canonical = canonical
            families.occurrences = occurrences
    except (sqlite3.Error, OSError):
        # The ordinary duplicate stage still has its identity rows.
        return


def _bounded_copy_occurrences(
    conn: sqlite3.Connection, kept_ids: set[int], time_from: float | None, time_to: float | None,
    *, event_time_dates: bool,
) -> dict[int, tuple[int, int, float]]:
    from .store import MESSAGE_COPY_TABLE, _message_event_time_sql, same_message_copy_sql

    time_filters = []
    args = [json.dumps(sorted(kept_ids))]
    has_observed_at = event_time_dates and any(
        row[1] == "observed_at" for row in conn.execute("PRAGMA table_info(messages)")
    )
    event_time = _message_event_time_sql("m.", enabled=event_time_dates, has_observed_at=has_observed_at)
    if time_from is not None:
        time_filters.append(f"{event_time} >= ?")
        args.append(time_from)
    if time_to is not None:
        time_filters.append(f"{event_time} <= ?")
        args.append(time_to)
    # As in message_copy.copy_occurrences, SQLite takes the timestamp from
    # the row supplying the single MAX(store_id).
    rows = conn.execute(
        f"""
        SELECT c.copy_of, COUNT(*), MAX(m.store_id), m.timestamp
        FROM json_each(?) wanted
        JOIN {MESSAGE_COPY_TABLE} c ON c.copy_of = wanted.value
        JOIN messages k ON k.store_id = c.copy_of
        JOIN messages m ON m.store_id = c.store_id
        WHERE m.store_id > k.store_id AND {same_message_copy_sql('k', 'm')}
          AND {' AND '.join(time_filters)}
        GROUP BY c.copy_of
        """,
        args,
    )
    return {int(kept): (int(count), int(latest), timestamp) for kept, count, latest, timestamp in rows}


def rrf_fuse(
    arms: list[list[dict[str, Any]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Reciprocal-rank fusion over ranked hit arms, keyed by hit identity.

    Each entry accumulates ``weight_arm / (k + rank)`` across the arms it appears
    in. Returns entries ordered by descending RRF score with the source hit under
    ``hit``, the fused score under ``rrf_score``, and each arm's 1-based rank in
    ``ranks`` (keyed by arm index). Callers own arm-specific metadata (which arm
    is FTS vs semantic, confidence, snippet provenance).

    ``weights`` optionally scales each arm's per-rank contribution (positional,
    aligned to ``arms``). It defaults to ``1.0`` for every arm, which is
    byte-identical to unweighted RRF -- a weak arm can then be down-weighted so a
    3-arm hybrid is never dragged below its best arm (measured on LongMemEval:
    naive equal-weight fusion cost 21 R@5 points versus pure vectors because the
    weak FTS arm got equal say). A ``weights`` shorter than ``arms`` (or with a
    missing/non-finite entry) falls back to ``1.0`` for the unspecified arms. A
    negative entry is clamped to ``0.0`` (the arm drops out) rather than allowed
    to invert rank-monotonicity.

    A single identity that appears more than once within the SAME arm (e.g. a
    message chunked into several pieces, each a separate chunk-arm hit) is
    collapsed to its best (first, since arms are best-first ordered) rank and
    contributes exactly one ``weight_arm / (k + rank)`` term for that arm --
    otherwise a multi-chunk message double-counts and out-scores a genuine
    higher-rank match (RRF-1).
    """

    def _arm_weight(arm_index: int) -> float:
        if weights is None or arm_index >= len(weights):
            return 1.0
        raw = weights[arm_index]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return 1.0
        if value != value or value in (float("inf"), float("-inf")):
            return 1.0
        if value < 0.0:
            # A negative weight would invert rank-monotonicity (a rank-1 hit
            # scoring below a rank-2 hit). Clamp to 0.0 so the arm cleanly drops
            # out of the fusion rather than corrupting the ordering.
            return 0.0
        return value

    fused: dict[tuple[str, Any], dict[str, Any]] = {}
    for arm_index, arm in enumerate(arms):
        weight = _arm_weight(arm_index)
        for rank, hit in enumerate(arm, start=1):
            key = _hit_identity(hit)
            entry = fused.setdefault(
                key, {"hit": dict(hit), "rrf_score": 0.0, "ranks": {}}
            )
            if arm_index in entry["ranks"]:
                # Already scored this identity for this arm at a better rank.
                continue
            entry["ranks"][arm_index] = rank
            entry["rrf_score"] += weight / (k + rank)
    return sorted(
        fused.values(),
        key=lambda entry: (
            -float(entry["rrf_score"]),
            *(int(entry["ranks"].get(i, 10**9)) for i in range(len(arms))),
            _hit_identity(entry["hit"]),
        ),
    )


# Recency boost half-life (30 days) and its floor: a memory's rank_score is
# multiplied by 2**(-age/half_life), clamped so age never zeroes an otherwise
# strong hit — it only nudges toward newer memories.
_LCM_RECALL_RECENCY_HALF_LIFE_S = 30 * 24 * 3600.0
_LCM_RECALL_RECENCY_FLOOR = 0.5
_LCM_RECALL_RRF_K = 60
# For the model's own lcm_recall when only the word search has hits. Age can halve a score. For the
# best match that is worth 61 places with 60, more than the 50 hits ranked at the default limit, so any recent
# hit stood above it. With 16 it is worth 17 places. Smaller values also lift old values of changed facts
# above their newer ones on long pages.
_LCM_RECALL_WORDS_ONLY_RRF_K = 16
# FTS anchor slot (#950): the FTS arm's best message, when fusion pushed it out
# of the delivered window, takes the slot of the 10th distinct session at most.
_LCM_RECALL_FTS_ANCHOR_SLOTS = 10


def _lcm_recall_recency_boost(
    timestamp: Any, *, now: float, floor: float = _LCM_RECALL_RECENCY_FLOOR,
) -> float:
    """Half-life recency multiplier in ``[floor, 1.0]`` (newer => closer to 1)."""
    try:
        ts = float(timestamp or 0.0)
    except (TypeError, ValueError):
        ts = 0.0
    if ts <= 0:
        return floor
    age = max(0.0, now - ts)
    boost = 2.0 ** (-(age / _LCM_RECALL_RECENCY_HALF_LIFE_S))
    return max(floor, boost)


def _lcm_recall_excerpt_expand_hint(hit: dict[str, Any]) -> str:
    offset = int(hit.get("content_offset") or 0)
    return f"lcm_expand(store_id={hit.get('store_id')}, content_offset={offset})"


def fuse_candidates(
    arm_hits: dict[str, list[dict[str, Any]]],
    weights: dict[str, float] | None,
    *,
    words_only_k: int | None = None,
) -> tuple[list[dict[str, Any]], list[str], list[float]]:
    """Fuse recall arms and retain paired spans and alternative representations.

    Returns candidates plus the active arm order and aligned weights used by
    provenance and anchor placement. Input hits are not modified. ``words_only_k``
    replaces the RRF constant when the word search is the only arm with hits.
    """
    # -- RRF fusion over the arms that produced hits (order fixes base-hit win) --
    # Per-arm weights down-weight the weak FTS arm so the 3-arm hybrid is never
    # dragged below its best arm (measured −21 R@5 on LongMemEval for naive
    # equal-weight fusion). Weights echo into provenance below.
    arm_order = [name for name in ("fts", "summary", "chunk") if arm_hits.get(name)]
    configured_arm_weights = weights or {}
    arm_weights = [float(configured_arm_weights.get(name, 1.0)) for name in arm_order]
    ordered = rrf_fuse(
        [arm_hits[name] for name in arm_order],
        k=words_only_k if words_only_k is not None and arm_order == ["fts"] else _LCM_RECALL_RRF_K,
        weights=arm_weights,
    )

    # Merge chunk-arm provenance onto a message whose store_id also surfaced via
    # FTS. The chunk list is best-first, so keep the BEST-ranked chunk per store
    # (setdefault, not a plain comprehension which keeps the WORST last entry --
    # F1-chunk-dedupe-wrong-span). When both arms carry the message, the merged
    # hit takes the better-ranked arm's snippet AND its offsets together so the
    # displayed preview and the expand handle describe the SAME span (DEDUPE-1);
    # a mismatched snippet/offset pair pointed at two different parts of the
    # message. arm_order fixes the fused base object to the earliest arm, so we
    # compare per-arm ranks explicitly rather than trusting insertion order.
    chunk_by_store: dict[Any, dict[str, Any]] = {}
    for chunk_hit in arm_hits.get("chunk", []):
        chunk_by_store.setdefault(chunk_hit.get("store_id"), chunk_hit)
    # Every OTHER arm's representation of the same row is kept alongside the
    # fused base rather than discarded. Fusion picks one base per identity (the
    # earliest arm, so FTS when it hit), but an FTS snippet is a match window
    # with markers -- not a verbatim span -- so a row whose only surviving
    # representation is the FTS one cannot be cited beyond the hydration budget
    # even though the chunk or summary-source excerpt of that same row could be.
    # Reference-strict verification tries these in order and delivers the first
    # that the row actually supports.
    alternates_by_store: dict[Any, list[dict[str, Any]]] = {}
    for arm_name in ("summary", "chunk"):
        for other_hit in arm_hits.get(arm_name, []):
            if other_hit.get("kind") != "message_excerpt":
                continue
            alternates_by_store.setdefault(other_hit.get("store_id"), []).append(
                other_hit
            )
    chunk_arm_index = arm_order.index("chunk") if "chunk" in arm_order else None
    fts_arm_index = arm_order.index("fts") if "fts" in arm_order else None
    for entry in ordered:
        hit = entry["hit"]
        if hit.get("kind") != "message_excerpt":
            continue
        entry["_alternates"] = [
            other
            for other in alternates_by_store.get(hit.get("store_id"), [])
            if other is not hit
        ]
        chunk_hit = chunk_by_store.get(hit.get("store_id"))
        if chunk_hit is None:
            continue
        ranks = entry["ranks"]
        chunk_rank = ranks.get(chunk_arm_index) if chunk_arm_index is not None else None
        fts_rank = ranks.get(fts_arm_index) if fts_arm_index is not None else None
        # Adopt the chunk arm's span+snippet when the base hit lacks a span (a
        # pure-FTS base) OR the chunk arm ranked this message at least as well as
        # the FTS arm. Lower rank number == better.
        chunk_wins = not hit.get("chunk_span") or (
            chunk_rank is not None
            and (fts_rank is None or chunk_rank <= fts_rank)
        )
        if chunk_wins:
            hit["chunk_span"] = chunk_hit.get("chunk_span")
            hit["content_offset"] = chunk_hit.get("content_offset", 0)
            hit["snippet"] = chunk_hit.get("snippet") or hit.get("snippet")
            hit["expand_hint"] = _lcm_recall_excerpt_expand_hint(hit)

    return ordered, arm_order, arm_weights


def apply_prior(
    entries: list[dict[str, Any]], scope_ids: set[str], now: float, bias: float,
    *, recency_floor: float = _LCM_RECALL_RECENCY_FLOOR,
) -> list[dict[str, Any]]:
    """Return scope/recency-ranked entries using the caller's explicit clock.

    Scores and order change only on fresh entry dictionaries; source hits and
    input entries are retained unchanged. No clock or store is read here.
    """
    # -- Scope-prior + recency rescoring. Applied BEFORE the rerank window is
    #    selected so an item the prior lifts into the true top-N is the one
    #    actually reranked (RERANK-1). The caller includes the running chat's
    #    compression predecessors so a session rotation keeps the boost (SCOPE-1). --
    ordered = [dict(entry) for entry in entries]
    for entry in ordered:
        hit = entry["hit"]
        rank_score = float(entry.get("rrf_score", 0.0))
        is_current = 1.0 if hit.get("session_id") in scope_ids else 0.0
        recency = _lcm_recall_recency_boost(
            entry.get("_prior_timestamp", hit.get("timestamp")), now=now, floor=recency_floor,
        )
        entry["_final_score"] = rank_score * (1.0 + bias * is_current) * recency
    ordered.sort(
        key=lambda entry: (
            -float(entry["_final_score"]),
            -float(entry.get("rrf_score", 0.0)),
            _hit_identity(entry["hit"]),
        )
    )

    return ordered


def rows_in_window(
    rows: dict[int, dict[str, Any]], scope_ids: set[str], live_messages: list[dict[str, Any]] | None,
) -> set[int]:
    """This chat's stored messages that the model still reads, by ``store_id``.

    A message counts as read only when its stored text stands word for word, from the same speaker, in the list
    the host sent with the tool call. A row the host dropped or shortened does not count.
    """
    live = {(message.get("role"), normalize_content_value(message.get("content")))
            for message in live_messages or () if isinstance(message, dict)}
    return {store_id for store_id, row in rows.items()
            if row.get("content") and row.get("session_id") in scope_ids and (row.get("role"), row["content"]) in live}


def window_rows_last(ordered: list[dict[str, Any]], window: set[int]) -> list[dict[str, Any]]:
    """Put the messages of ``window`` behind every other hit; both groups keep their order, every hit its score."""
    return sorted(ordered, key=lambda entry: entry["hit"].get("node_id") is None and entry["hit"].get("store_id") in window)


def words_then_meaning(
    words: list[dict[str, Any]], nearest: list[dict[str, Any]], usual: list[dict[str, Any]], limit: int,
) -> list[dict[str, Any]]:
    """The order while most of the history has no vector yet: the page of the word search, its last places by meaning.

    A message without a vector can be found by its words only. In the ``usual`` order the messages that both
    searches found push it off the page, so that half an index finds less than none. ``nearest`` holds the
    messages in the order of the search by meaning.
    """
    kept = limit - limit // 4
    page = {_hit_identity(entry["hit"]) for entry in words[:kept]}
    extra = [entry for entry in nearest if _hit_identity(entry["hit"]) not in page][:limit - kept]
    ordered: dict[Any, dict[str, Any]] = {}
    for entry in words[:kept] + extra + words[kept:] + nearest + usual:
        ordered.setdefault(_hit_identity(entry["hit"]), entry)
    return list(ordered.values())


def keep_word_hits(
    ordered: list[dict[str, Any]], words: list[dict[str, Any]], limit: int, *, anchor: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Put those of ``words`` that the page leaves out on its lowest other places; ``anchor`` stays."""
    kept = {_hit_identity(entry["hit"]) for entry in words}
    late = [entry for entry in ordered[limit:] if _hit_identity(entry["hit"]) in kept]
    if not late:
        return ordered
    out = [e for e in ordered[:limit] if e is not anchor and _hit_identity(e["hit"]) not in kept][-len(late):]
    moved = {id(entry) for entry in late + out}
    rest = [[e for e in part if id(e) not in moved] for part in (ordered[:limit], ordered[limit:])]
    return rest[0] + late + out + rest[1]


def swap_in_best_summary(ordered, arm_hits, limit):
    """Let the summary arm's best summary take the place of the lowest other summary in the window.

    Age and the current chat can rank a weaker summary above the one that fits best. Rank-only: scores are
    untouched. The two summaries change places, so every message keeps its own, also behind the window;
    without another summary in the window nothing moves.
    """
    best = _hit_identity(arm_hits["summary"][0]) if arm_hits.get("summary") else ("message", None)
    at = next((i for i, entry in enumerate(ordered) if _hit_identity(entry["hit"]) == best), -1)
    if best[0] != "node" or at < limit:
        return ordered
    slot = next((i for i in reversed(range(limit)) if ordered[i]["hit"].get("node_id") is not None), None)
    if slot is None:
        return ordered
    ordered = list(ordered)
    ordered[slot], ordered[at] = ordered[at], ordered[slot]
    return ordered


def fts_anchor_index(ordered, arm_hits, arm_order, limit, arm_weights=None):
    """Find the enabled FTS anchor, including a representative of a replay group."""
    if len(arm_order) < 2 or "fts" not in arm_order or limit < 4 or not arm_hits.get("fts"):
        return None
    fts_index = arm_order.index("fts")
    if arm_weights is not None and fts_index < len(arm_weights) and arm_weights[fts_index] <= 0:
        return None
    anchor = _hit_identity(arm_hits["fts"][0])
    return next((i for i, entry in enumerate(ordered) if (
        _hit_identity(entry["hit"]) == anchor
        or (anchor[0] == "message" and anchor[1] in entry["hit"].get("duplicate_store_ids", []))
    )), None)


def place_fts_anchor(
    ordered: list[dict[str, Any]],
    arm_hits: dict[str, list[dict[str, Any]]],
    arm_order: list[str],
    limit: int,
    slots: int = _LCM_RECALL_FTS_ANCHOR_SLOTS,
    *,
    arm_weights: list[float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep the FTS arm's best message inside the delivered window (#950).

    Rank-only: when the FTS arm's raw position-1 message fell outside the first
    ``limit`` fused entries, it moves to the start of the S-th distinct session
    of that window (S = min(limit, slots)), else to slot ``limit``. At most one
    entry moves and at most one session leaves the window. ``rrf_score`` and
    ``_final_score`` are untouched, and the moved entry reports its own score,
    so a relevance floor applied to the serialized score still sees the hit's
    true strength (delivered scores need not be monotone around it).
    Inert unless at least two arms ran and FTS is one of them, so FTS-only
    output is unchanged. Also inert when ``arm_weights`` (the weights
    ``rrf_fuse`` used, aligned to ``arm_order``) gives the FTS arm a weight of
    zero or less: an operator who switched the arm off gets no anchor from it.
    """
    info: dict[str, Any] = {"fired": False, "position": None}
    j = fts_anchor_index(ordered, arm_hits, arm_order, limit, arm_weights)
    if j is None or j < limit:
        return ordered, info
    window = ordered[:limit]
    target = min(limit, slots)
    cut = limit - 1
    seen: list[Any] = []
    for i, entry in enumerate(window):
        sid = entry["hit"].get("session_id")
        if sid and sid not in seen:
            seen.append(sid)
            if len(seen) == target:
                cut = i
                break
    cut = min(cut, limit - 1)
    ordered = list(ordered)
    entry = ordered.pop(j)
    info.update(fired=True, position=cut + 1)
    return ordered[:cut] + [entry] + ordered[cut:], info
