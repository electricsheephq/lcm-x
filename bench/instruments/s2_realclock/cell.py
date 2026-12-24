"""Synthetic SQLite work and probes around the unchanged recall path."""

import json
import sqlite3
import threading
import time
from contextlib import ExitStack, closing, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from bench.instruments.history_card import cells
from hermes_lcm import tools, vector_store

HEAVY = "inv_2041_x9"
LIGHT = "tangerine"
WORKER_NAME = "lcm-full-text"
# Dense positional lists make the literal identifier match and relevance sort
# expensive without inserting long unrelated payloads or delaying workers by hand.
DENSE = (HEAVY + " ") * 512


@contextmanager
def fixture(db, max_store_bytes):
    config = cells.LCMConfig.from_env()
    provider = cells.StubProvider()
    config.embedding_provider, config.embedding_model = provider.provider_id, provider.model_id
    config.database_path = str(db)
    stamp = cells._timestamp(cells.DAY)
    with (
        closing(cells.MessageStore(db, ingest_protection_config=config)) as store,
        closing(cells.SummaryDAG(db)) as dag,
        patch.object(tools, "resolve_provider", return_value=provider),
    ):
        conn = store._conn
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        conn.execute(f"PRAGMA max_page_count={max_store_bytes // page_size}")
        targets = {
            HEAVY: cells._append(store, "target", DENSE, stamp + 1),
            LIGHT: cells._append(store, "target", LIGHT, stamp + 1),
        }
        source = cells._append(store, "semantic", "A summary source without the search targets", stamp)
        node = dag.add_node(cells.SummaryNode(
            session_id="semantic", depth=0, summary="Background planning notes",
            token_count=4, source_token_count=8, source_ids=[source], source_type="messages",
            created_at=stamp, earliest_at=stamp, latest_at=stamp,
        ))
        with closing(vector_store.VectorStore(db, config=config)) as vectors:
            vectors.register_profile(provider.model_id, provider.provider_id, provider.dim)
            identity = vectors.capture_identity(provider.model_id, provider=provider.provider_id)
            vectors.record_embedding(str(node), "summary", provider.model_id, provider.embed_query(""), identity=identity)
        engine = SimpleNamespace(_config=config, _store=store, _dag=dag,
                                 _hermes_home=str(db.parent), current_session_id="current")
        yield engine, targets, stamp


def extend_store(engine, stamp, first, scale):
    # Use the product schema and FTS triggers. Batch the fixture inserts to
    # avoid charging one durable ingest transaction per identical-shaped row.
    conn = engine._store._conn
    for start in range(first, scale, 512):
        with conn:
            conn.executemany(
                "INSERT INTO messages (session_id, source, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
                (("dense", "chat", "user", f"{DENSE} sample {i}", stamp)
                 for i in range(start, min(start + 512, scale))),
            )
    pages = conn.execute("PRAGMA page_count").fetchone()[0]
    page_size = conn.execute("PRAGMA page_size").fetchone()[0]
    return pages * page_size


def uncapped(engine, query, target):
    started = time.monotonic()
    hits, error = tools._lcm_recall_fts_arm(
        engine, query, candidate_limit=50, deadline=started + 300, excluded_session_ids=set(),
    )
    elapsed = time.monotonic() - started
    if error is not None or not any(hit["store_id"] == target for hit in hits):
        raise RuntimeError(f"calibration search failed to find {query!r}: {error}")
    return elapsed


def pool_snapshot():
    slots = tools._lcm_full_text_worker_slots
    with slots._cond:
        free = slots._value
    threads = [thread.name for thread in threading.enumerate() if thread.name == WORKER_NAME]
    return free, threads


class Probe:
    """Measure arm hits, capacity rejects, and actual worker lifetimes."""

    def __init__(self):
        self.worker_runs = []
        self.call_id = None
        self.attempts = []
        self.deadline = None

    @contextmanager
    def installed(self):
        arm = tools._lcm_recall_fts_arm
        grep = tools._lcm_grep_full_text_with_deadline
        run = tools._run_within_deadline

        def observe_arm(*args, deadline, **kwargs):
            attempt = {"hits": [], "busy_pool": False}
            self.attempts.append(attempt)
            hits, error = arm(*args, deadline=deadline, **kwargs)
            attempt["hits"] = [hit["store_id"] for hit in hits]
            return hits, error

        def observe_grep(args, *, deadline, **kwargs):
            self.deadline = deadline
            return grep(args, deadline=deadline, **kwargs)

        def observe_worker(fn, *, remaining_s, name, worker_slots=None):
            if worker_slots is not tools._lcm_full_text_worker_slots:
                return run(fn, remaining_s=remaining_s, name=name, worker_slots=worker_slots)
            row = {"call_id": self.call_id, "attempt": len(self.attempts),
                   "deadline_monotonic_s": self.deadline, "abandoned": False, "hit_count": 0}

            def measure():
                row["start_monotonic_s"] = time.monotonic()
                self.worker_runs.append(row)
                try:
                    payload = fn()
                except BaseException as exc:
                    row["outcome"] = type(exc).__name__
                    raise
                else:
                    row["hit_count"] = sum(hit.get("store_id") is not None for hit in payload.get("results", []))
                    row["outcome"] = (
                        "timeout" if payload.get("timeout") else
                        "error" if payload.get("error") or payload.get("message_search_error") else "ok"
                    )
                    return payload
                finally:
                    row["end_monotonic_s"] = time.monotonic()
                    row["past_deadline_ms"] = max(0.0, row["end_monotonic_s"] - row["deadline_monotonic_s"]) * 1000

            try:
                return run(measure, remaining_s=remaining_s, name=name, worker_slots=worker_slots)
            except tools._WorkerCapacityError:
                self.attempts[-1]["busy_pool"] = True
                raise
            except TimeoutError as exc:
                # The worker may also raise TimeoutError itself. Only the
                # join-timeout diagnostic means the caller stopped waiting.
                row["abandoned"] = str(exc) == f"{name} exceeded the semantic latency budget"
                raise

        with ExitStack() as stack:
            stack.enter_context(patch.object(tools, "_lcm_recall_fts_arm", observe_arm))
            stack.enter_context(patch.object(tools, "_lcm_grep_full_text_with_deadline", observe_grep))
            stack.enter_context(patch.object(tools, "_run_within_deadline", observe_worker))
            yield

    def recall(self, engine, *, round_no, kind, position, target):
        query = HEAVY if kind == "heavy" else LIGHT
        self.call_id = f"{round_no}/{kind}/{position}"
        self.attempts = []
        timings = []
        token = tools._recall_dispatch_timing.set(timings)
        try:
            free, threads = pool_snapshot()
            started = time.monotonic()
            response = tools.lcm_recall({"query": query}, engine=engine)
            elapsed_ms = (time.monotonic() - started) * 1000
        finally:
            tools._recall_dispatch_timing.reset(token)
        payload = json.loads(response)
        provenance = payload["provenance"]
        rerun = provenance.get("fts_rerun", False)
        reasons = payload.get("degraded_reasons", payload.get("degraded_reason", "").split("; "))
        return {
            "call_id": self.call_id, "round": round_no, "kind": kind, "position": position, "query": query,
            "fts_hits": sum(len(attempt["hits"]) for attempt in self.attempts),
            "fts_coverage": provenance["coverage"].get("fts"),
            "summary_coverage": provenance["coverage"].get("summary"),
            "degraded_reasons": [reason for reason in reasons if reason],
            "timeout": payload.get("timeout", False), "provenance": {"fts_rerun": rerun},
            "first_fts_capped_expiry": timings[0].fts_capped,
            "busy_pool": any(attempt["busy_pool"] for attempt in self.attempts),
            "target_found": any(target in attempt["hits"] for attempt in self.attempts),
            "target_found_in_rerun": rerun and any(target in attempt["hits"] for attempt in self.attempts[1:]),
            "elapsed_ms": elapsed_ms, "free_fts_slots": free, "live_fts_threads": threads,
        }

    def drain(self):
        # Never join between recalls. A bounded drain after the sequence makes
        # completed records available for the last abandoned workers too.
        deadline = time.monotonic() + 30
        for thread in threading.enumerate():
            if thread.name == WORKER_NAME:
                thread.join(max(0, deadline - time.monotonic()))
                if thread.is_alive():
                    raise RuntimeError("full-text worker did not drain within 30 seconds; runs are incomplete")


def is_store_limit(exc):
    return getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL
