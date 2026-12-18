"""Synthetic stores and the observations recorded for each history-card cell."""

import json
import logging
import sqlite3
import time
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

from bench.instruments.gate_kit.live_rows.rt import ro_uri, stored_identity
from bench.instruments.quick_card.report import compare_store, scored_growth
from bench.instruments.quick_card.run import scored_row_keys
from hermes_lcm import rollup_builder, tools, vector_store
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.rollup_store import RollupStore
from hermes_lcm.search_query import extract_quoted_phrases, is_identifier_shaped_query
from hermes_lcm.store import MessageStore

QUERIES = (
    ("identifier", "inv_2041_x9", "inv_2041_x9"),
    ("quoted", '"cobalt harbor"', "cobalt harbor"),
    ("plain", "tangerine", "tangerine"),
)
OLD_SUMMARIES = 4097
UNDER_LIMIT_OLD_SUMMARIES = 4093  # With two new leaves, 4,095 summaries total.
DAY = date(2026, 8, 12)


class StubProvider:
    provider_id = "history-stub"
    model_id = "history-stub-v1"
    dim = 2

    def embed_query(self, text):
        return [1.0, 0.0]


@contextmanager
def store_check(db):
    identity, keys = stored_identity(db), scored_row_keys(db)
    counts = {}
    yield counts
    counts.update(compare_store(identity, stored_identity(db)))
    counts["duplicated"] = scored_growth(keys, scored_row_keys(db), new_host_rows=0)["duplicated"]


def _append(store, session, text, timestamp):
    return store.append(session, {"role": "user", "content": text, "timestamp": timestamp}, source="chat")


def _recall_answer(engine, provider, query, target, semantic_node):
    clock = 100.0
    request_deadline = clock + engine._config.recall_query_timeout_s
    calls = []
    first_expired = False
    real_fts = tools._lcm_recall_fts_arm

    def monotonic():
        return clock

    def fts(*args, deadline, **kwargs):
        nonlocal clock, first_expired
        first = not calls
        calls.append("fts")
        if first:
            clock = deadline
        hits, error = real_fts(*args, deadline=deadline, **kwargs)
        if first:
            first_expired = bool(error and error.get("timeout") and clock == deadline < request_deadline)
        return hits, error

    def spy(name, arm):
        def call(*args, **kwargs):
            calls.append(name)
            return arm(*args, **kwargs)
        return call

    with (
        patch.object(time, "monotonic", monotonic),
        patch.object(vector_store, "_monotonic", monotonic),
        patch.object(tools, "resolve_provider", return_value=provider),
        patch.object(tools, "_lcm_recall_fts_arm", fts),
        patch.object(tools, "_lcm_recall_summary_arm", spy("summary", tools._lcm_recall_summary_arm)),
        patch.object(tools, "_lcm_recall_chunk_arm", spy("chunk", tools._lcm_recall_chunk_arm)),
    ):
        started = time.perf_counter()
        response = tools.lcm_recall({"query": query, "include": "all"}, engine=engine)
        elapsed_ms = (time.perf_counter() - started) * 1000
    payload = json.loads(response)
    hits = payload["hits"]
    answer = {
        "target_rank": next((rank for rank, hit in enumerate(hits, 1) if hit.get("store_id") == target), "absent"),
        "arms_called": calls,
        "first_fts_capped_expiry": first_expired,
        "fts_rerun": calls.count("fts") > 1,
        "semantic_hit_returned": any(hit.get("node_id") == semantic_node for hit in hits),
        "degraded_reason": payload.get("degraded_reason", ""),
        "identifier_route": is_identifier_shaped_query(query),
        "quoted_phrases": extract_quoted_phrases(query),
    }
    if isinstance(payload.get("degraded_reasons"), list):
        answer["degraded_reasons"] = payload["degraded_reasons"]
    return answer, elapsed_ms


def recall_cell(db):
    config = LCMConfig.from_env()
    provider = StubProvider()
    config.embedding_provider, config.embedding_model = provider.provider_id, provider.model_id
    config.database_path = str(db)
    stamp = _timestamp(DAY)
    with closing(MessageStore(db, ingest_protection_config=config)) as store, closing(SummaryDAG(db)) as dag:
        targets = {kind: _append(store, kind, text, stamp) for kind, _, text in QUERIES}
        semantic_row = _append(store, "semantic", "A summary source without the search targets", stamp)
        node = dag.add_node(SummaryNode(
            session_id="semantic", depth=0, summary="Background planning notes",
            token_count=4, source_token_count=8, source_ids=[semantic_row], source_type="messages",
            created_at=stamp, earliest_at=stamp, latest_at=stamp,
        ))
        with closing(vector_store.VectorStore(db, config=config)) as vectors:
            vectors.register_profile(provider.model_id, provider.provider_id, provider.dim)
            identity = vectors.capture_identity(provider.model_id, provider=provider.provider_id)
            vectors.record_embedding(str(node), "summary", provider.model_id, provider.embed_query(""), identity=identity)
        engine = SimpleNamespace(_config=config, _store=store, _dag=dag,
                                 _hermes_home=str(db.parent), current_session_id="current")
        rows = []
        with store_check(db) as counts:
            for kind, query, _ in QUERIES:
                target = targets[kind]
                answer, elapsed_ms = _recall_answer(engine, provider, query, target, node)
                rows.append(dict(cell="A", item_id=query, kind=kind, expect={"store_id": target},
                                 answer=answer, elapsed_ms=elapsed_ms,
                                 status="absent" if answer["target_rank"] == "absent" else "found"))
    return rows, counts


def _timestamp(day):
    return datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc).timestamp()


def _seed_rollup(store, dag, scope, old_summaries):
    old_month = DAY.replace(month=7, day=1)
    dag.connection.executemany(
        "INSERT INTO summary_nodes(session_id, summary, created_at) VALUES (?, ?, ?)",
        ((scope, f"Old summary {i}", _timestamp(old_month + timedelta(days=i % 31)))
         for i in range(old_summaries)),
    )
    dag.connection.commit()
    stamp = _timestamp(DAY)
    for text in ("New day first leaf", "New day second leaf"):
        row = _append(store, scope, text, stamp)
        dag.add_node(SummaryNode(
            session_id=scope, depth=0, summary=text, token_count=4, source_token_count=4,
            source_ids=[row], source_type="messages", created_at=stamp, earliest_at=stamp, latest_at=stamp,
        ))


def _tables(db):
    with closing(sqlite3.connect(ro_uri(db), uri=True)) as conn:
        names = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        return {
            name: Counter(conn.execute('SELECT * FROM "' + name.replace('"', '""') + '"'))
            for name, in names
        }


class _BuildFailures(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.observed_level = None
        self._levelno = logging.NOTSET

    def emit(self, record):
        if record.levelno > self._levelno and record.getMessage().startswith("LCM temporal rollup build failed"):
            self._levelno = record.levelno
            self.observed_level = record.levelname


def _build_rollups(store, dag, config, scope):
    def summarize(text, **_kwargs):
        return text, 1

    elapsed_ms = {}
    read_ms = {}

    def measure(period, build):
        read_seconds = 0.0

        def timed(read):
            def wrapper(*args, **kwargs):
                nonlocal read_seconds
                start = time.perf_counter()
                try:
                    return read(*args, **kwargs)
                finally:
                    read_seconds += time.perf_counter() - start

            return wrapper

        with ExitStack() as stack:
            for name in ("_scope_frontier", "_canonical_aggregate_sources", "_rollup_source_ids"):
                stack.enter_context(patch.object(rollup_builder, name, timed(getattr(rollup_builder, name))))
            stack.enter_context(patch.object(store, "get_rollup", timed(store.get_rollup)))
            start = time.perf_counter()
            build(store, dag, config, scope, DAY, summarizer=summarize)
            elapsed_ms[period] = (time.perf_counter() - start) * 1000
        read_ms[period] = read_seconds * 1000

    failures = _BuildFailures()
    logger = rollup_builder.logger
    level = logger.level
    logger.addHandler(failures)
    logger.setLevel(logging.DEBUG)
    try:
        measure("day", rollup_builder.build_day)
        day = store.get_rollup("day", DAY.isoformat(), scope)
        measure("week", rollup_builder.build_week)
        measure("month", rollup_builder.build_month)
    finally:
        logger.removeHandler(failures)
        logger.setLevel(level)
    week_start = DAY - timedelta(days=DAY.weekday())
    week = store.get_rollup("week", week_start.isoformat(), scope)
    month = store.get_rollup("month", DAY.replace(day=1).isoformat(), scope)
    error = day["error"] if day else None
    ready = {
        period: row
        for period, row in (("day", day), ("week", week), ("month", month))
        if row and row["status"] == "ready"
    }
    source_node_ids = {period: row["source_node_ids"] for period, row in ready.items()}
    answer = {
        "day": DAY.isoformat(),
        "outcome": "built" if "day" in ready else "failed",
        "day_status": day["status"] if day else "missing",
        "exception_class": error.partition(": ")[0] if day and day["status"] == "failed" and error else None,
        "error": error,
        "failure_log_level": failures.observed_level,
        "week": week["status"] if week else "missing",
        "month": month["status"] if month else "missing",
        "week_outcome": "built" if "week" in ready else "failed",
        "month_outcome": "built" if "month" in ready else "failed",
        "summary_sha256": {
            period: sha256(row["summary"].encode("utf-8")).hexdigest() for period, row in ready.items()
        },
        "source_node_ids": source_node_ids,
        "source_node_ids_sha256": {
            period: sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
            for period, ids in source_node_ids.items()
        },
    }
    return answer, elapsed_ms, read_ms


def rollup_cell(db, *, old_summaries=OLD_SUMMARIES):
    config = LCMConfig.from_env()
    config.database_path = str(db)
    scope = "rollup-session"
    fixture = "under-limit" if old_summaries == UNDER_LIMIT_OLD_SUMMARIES else "over-limit"
    with (
        closing(MessageStore(db, ingest_protection_config=config)) as messages,
        closing(SummaryDAG(db)) as dag,
        closing(RollupStore(db)) as store,
    ):
        _seed_rollup(messages, dag, scope, old_summaries)
        # Settle the fixture's single-day insert events before measuring a build.
        summary_count = old_summaries + 2
        store.drain_invalidations(event_limit=summary_count, day_budget=summary_count)
        if store.has_pending_invalidations(scope):
            raise RuntimeError(f"History card fixture {fixture} still has rollup invalidations")
        before = _tables(db)
        with store_check(db) as counts:
            answer, elapsed_ms, read_ms = _build_rollups(store, dag, config, scope)
        after = _tables(db)
    counts["tables_changed"] = sorted(name for name in before.keys() | after.keys() if before.get(name) != after.get(name))
    counts["fixture"] = fixture
    item_id = f"{DAY}/under-limit" if fixture == "under-limit" else DAY.isoformat()
    return [dict(cell="B", item_id=item_id, kind="rollup_day", fixture=fixture, expect="built",
                 answer=answer, elapsed_ms=elapsed_ms, read_ms=read_ms, status=answer["outcome"])], counts
