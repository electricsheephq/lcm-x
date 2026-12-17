"""Host dispatch, with only model resolution replaced by an offline stub."""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import patch

from hermes_lcm import embedding_maintenance, tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import default_chunk_model
from hermes_lcm.engine import LCMEngine
from hermes_lcm.ingest_policy import embedding_privacy_revision, embedding_provider_requires_privacy
from hermes_lcm.vector_store import VectorStore

from .read import ARMS, BUSY, MODES, ROUNDS, SEMANTIC_BUSY
from .safety import RehearsalError

COVERAGE = {"ok", "full", "full_approx", "bounded", "none", "disabled"}
CODES = {"ok", "capped", "expired", "busy", "error"}
REASONS = BUSY | {
    "full-text arm capped to preserve semantic recall budget", "full-text rerun expired",
    "full-text arm unavailable", "session exclusion scope resolution timed out",
    "embedding provider is not configured", "chunk embedding provider is not configured",
    "semantic retrieval is disabled", "summary vectors are unavailable", "chunk vectors are unavailable",
    "cpu_limited",
}
captured = ContextVar("rehearsal_timing", default=None)


@dataclass(frozen=True)
class Stub:
    provider_id: str
    model_id: str
    dim: int
    vector: tuple

    def embed_query(self, _query):
        return self.vector


# Table and column names are static, with one query per supported corpus type.
VECTOR_SQL = {
    "summary": (
        "SELECT v.vec FROM lcm_embedding_vectors v JOIN lcm_embedding_meta m USING (embedded_id, identity_hash) "
        "JOIN summary_nodes s ON s.node_id = CAST(m.embedded_id AS INTEGER) "
        "WHERE v.identity_hash=? AND m.archived=0"
    ),
    "chunk": (
        "SELECT v.vec FROM lcm_chunk_vectors v JOIN lcm_chunk_meta m USING (chunk_id, identity_hash) "
        "JOIN messages s ON s.store_id=m.store_id WHERE v.identity_hash=? AND m.archived=0"
    ),
}


def active_stubs(conn):
    profiles = conn.execute(
        "SELECT provider, model_name, dim, identity_hash, dtype, task, revision "
        "FROM lcm_embedding_profile WHERE active=1 AND archived_at IS NULL "
        "AND task IN ('summary', 'chunk', 'summary+prefix', 'chunk+prefix') "
        "ORDER BY task, registered_at DESC, identity_hash DESC"
    ).fetchall()
    if not profiles:
        raise RehearsalError("no active embedding profile for an offline stub")
    summary = next((profile for profile in profiles if profile[5].startswith("summary")), profiles[0])
    config = LCMConfig(embeddings_enabled=True, embeddings_enabled_explicit=True,
                       embedding_provider=summary[0], embedding_model=summary[1])
    stubs = {}
    models_with_vectors = set()
    can_suppress = any(row[1] == "suppressed_at" for row in conn.execute("PRAGMA table_info(summary_nodes)"))
    expected = {"summary": summary[1], "chunk": default_chunk_model(summary[0], summary[1])}
    for provider, model, dim, identity, dtype, task, revision in profiles:
        kind = task.split("+")[0]
        if provider != summary[0] or model != expected[kind]:
            continue
        if task != kind:
            raise RehearsalError("prefixed embedding profile requires its original settings")
        if embedding_provider_requires_privacy(provider) and revision != embedding_privacy_revision(config):
            config.embedding_privacy_enabled = True
            if revision != embedding_privacy_revision(config):
                raise RehearsalError("embedding profile privacy revision requires its original settings")
        candidate = None
        sql = VECTOR_SQL[kind]
        if kind == "summary" and can_suppress:
            sql += " AND s.suppressed_at IS NULL"
        for (blob,) in conn.execute(sql, (identity,)):
            vec = VectorStore._decode_stored_vec(blob, dim, dtype)
            if vec and all(map(math.isfinite, vec)) and any(vec):
                candidate = vec
                break
        existing = stubs.get(model)
        if existing and existing.dim != dim:
            raise RehearsalError("shared query model has inconsistent vector dimensions")
        if not existing or (candidate and (kind == "summary" or model not in models_with_vectors)):
            stubs[model] = Stub(provider, model, dim, candidate or (1.0,) + (0.0,) * (dim - 1))
        if candidate:
            models_with_vectors.add(model)
    if not models_with_vectors:
        raise RehearsalError("no usable stored vector for an offline stub")
    template = next(iter(stubs.values()))
    for model in expected.values():
        stubs.setdefault(model, replace(template, model_id=model))
    return config, stubs


def host_engine(store, dag, config, home):
    # Same method as the registered host tool, without constructing a live engine.
    return SimpleNamespace(
        _disabled_tool_names=LCMEngine._disabled_tool_names, _store=store, _dag=dag,
        _config=config, _hermes_home=str(home), current_session_id="",
    )


@contextmanager
def observe(stubs):
    def keep_timing(timing):
        timings = captured.get()
        if timings is not None:
            timings.append(timing)

    def stub(config):
        return stubs[config.embedding_model]

    with ExitStack() as stack:
        stack.enter_context(patch.object(tools._RecallTiming, "log", keep_timing))
        stack.enter_context(patch.object(tools, "resolve_provider", stub))
        if next(iter(stubs.values())).provider_id == "fastembed":
            # The vector database already exists. Skip probing local model
            # installation because there is no model process in this run.
            stack.enter_context(patch.object(tools, "probe_provider_availability", return_value={"available": True}))
            stack.enter_context(patch.object(embedding_maintenance, "local_model_state", return_value=("present",)))
        yield


def call(engine, query, arm, round_no):
    timings = []
    token = captured.set(timings)
    try:
        start = time.monotonic()
        result = LCMEngine.handle_tool_call(engine, "lcm_recall", {"query": query["query"], "include": "all"})
        seconds = time.monotonic() - start
    finally:
        captured.reset(token)
    payload = json.loads(result)
    if len(timings) != 1 or "hits" not in payload:
        raise RehearsalError("host recall did not produce a measurable response")
    coverage = payload["provenance"]["coverage"]
    timing = timings[0]
    if not set(timing.fts_runs) <= CODES:
        raise RehearsalError("host emitted an unknown full-text timing code")
    reasons = payload.get("degraded_reason", "").split("; ")
    busy = any(reason.endswith(" worker capacity is exhausted") for reason in reasons)
    if timing.fts_capped and not (busy or payload.get("timeout") or {"summary", "chunk"}.intersection(timing.arms)):
        raise RehearsalError("offline stub failed to supply semantic hits for a capped recall")
    hits = payload["hits"]
    if busy:
        reasons.append(SEMANTIC_BUSY)
    return {
        "index": query["index"], "arm": arm, "round": round_no, "seconds": seconds,
        "cut": timing.fts_capped, "fts_runs": timing.fts_runs,
        "coverage": {key: value if value in COVERAGE else "other" for key in ("fts", "summary", "chunk")
                     if isinstance((value := coverage.get(key)), str)},
        "timeout": payload.get("timeout") is True,
        "reasons": sorted({reason if reason in REASONS else "other" for reason in reasons if reason}),
        "target_ranks": [rank for rank, hit in enumerate(hits, 1) if hit.get("store_id") in query["targets"]],
        "hits": len(hits),
    }


def wait_idle():
    for slots in (tools._lcm_full_text_worker_slots, tools._lcm_semantic_worker_slots):
        with slots._cond:
            slots._cond.wait_for(lambda: slots._value == slots._initial_value)


def exercise(engines, queries, guard):
    wait_idle()
    for query in queries:
        call(engines["off"], query, "off", 0)
        guard.check()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for mode in MODES:
            records = []
            for round_no in ROUNDS:
                arms = ARMS if round_no % 2 else ARMS[::-1]
                for arm in arms:
                    wait_idle()
                    engine = engines[arm]
                    if mode == "serial":
                        for query in queries:
                            row = call(engine, query, arm, round_no)
                            if SEMANTIC_BUSY in row["reasons"]:
                                guard.check()
                                wait_idle()
                                row = dict(call(engine, query, arm, round_no), busy_attempt=row)
                            records.append(row)
                            guard.check()
                    else:
                        # Submit each four-call group together. Both engines
                        # have a fixed arm even when workers outlive a call.
                        for first in range(0, len(queries), 4):
                            group = queries[first:first + 4]
                            tasks = [pool.submit(call, engine, query, arm, round_no) for query in group]
                            records.extend(task.result() for task in tasks)
                            guard.check()
            yield mode, records
