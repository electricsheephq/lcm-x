"""Count-only recall and reminder measurements on the rebuilt moments."""

import json
import math
import os
import random
import re
import socket
import sqlite3
import time
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from datetime import datetime
from unittest.mock import patch
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import asof, clock, os_network, prompt, stage0, stage0_embed, stage0_local

TARGETS = ("sources", "old", "new", "rule")
REASONS = (*stage0.REASONS, "after_boundary", "no_question", "no_vectors", "vector_not_run", "provider_error",
           "cache_miss", "recall_error", "no_calls", "empty_query", "missing_action", "structured_argument", "kept_out",
           "scan_cut", "text_not_run")
COVERAGE = ("ok", "full", "bounded", "full_approx", "none", "disabled")


def nullable_rank(value):
    return value is None or type(value) is int


RANKS = {key + "?": nullable_rank for key in TARGETS}
DIAGNOSTICS = {"seconds": read.number, "timeout": bool, "arms_run": [("fts", "summary", "chunk")],
               "fts_runs": [("ok", "busy", "capped", "expired", "error")],
               "coverage": {key + "?": COVERAGE for key in ("fts", "summary", "chunk")},
               "queries_cut": int, "reason?": REASONS}
RECALL = {**DIAGNOSTICS, "hits?": int, "message_ranks?": RANKS, "summary_ranks?": RANKS}
BLOCK = {**DIAGNOSTICS, "injected": bool, "why": ("injected", "skipped", "timeout", "privacy", "ineligible", "vector_failed"),
         "items": int, "tokens": int, "hit_ranks": RANKS}
CANDIDATE = {"row": int, "rank": int, "copies?": int, "targets?": [TARGETS], "role": ("user", "assistant", "tool", "system", "other"), "similarity": read.number,
             "tokens": int, "text_arm?": bool, "rule_like?": bool}
# The product returns its nearest chunks up to a limit; rows still in the prompt take places among them.
POOL = {**dict.fromkeys(("limit", "chunks", "rows", "eligible_rows", "copies_in_prompt"), int), "lowest?": read.number}
CHANGED = {**DIAGNOSTICS, "candidates?": [CANDIDATE], "ranks?": RANKS, "in_prompt?": [TARGETS], "pool?": POOL, "eligible_with_vector": int,
           "eligible_without_vector": int}
CALLS = {"calls_seen": int, "calls_malformed": int, "calls_nested": int, "turns_without_calls": int,
         "structured_arguments": int}
ROW = {"turn": int, "moment": int, "reason?": REASONS, "case?": int, "group?": int, "ungrouped?": bool,
       "trigger?": stage0.ACTION["trigger"], "absent?": {key + "?": int for key in TARGETS}, "neither?": int, "prompt?": stage0.FITTED,
       "reactive?": {"query": ("question", "turn_message"), "text": RECALL, "vector": RECALL},
       "block?": BLOCK, "changed?": CHANGED, "reminders?": [{"row": int, "position": [int], "reason?": REASONS,
                                                            "result?": CHANGED}], "calls?": CALLS}
# A name can be private (a path, a project, a tuned model). Public are only these words and version numbers; the rest is "other".
MODEL_ID = re.compile(r"(?:(?:anthropic|openai|openai-codex|google|openrouter)/){0,2}(?:"
                      r"claude-(?:fable|opus|sonnet|haiku)-[0-9]{1,2}(?:[.-][0-9]{1,2})?|"
                      r"gpt-[0-9](?:[.][0-9])?(?:-(?:sol|astra|terra|luna|mini|nano|codex))?|"
                      r"gemini-[0-9](?:[.][0-9])?(?:-(?:pro|flash|carbon|neon))?)"
                      r"(?:-20[0-9]{6})?(?:\[1m\])?")
PUBLIC = {"vectors": ("local", "voyage"), "cases_sha256?": read.keyed_hash, "recall_timeout": read.number, "label?": (stage0_local.LABEL,), "system_denies_network?": bool, "query_cache?": ("voyage", "stub"),
          "model_sha256?": read.keyed_hash, "tokenizer_sha256?": read.keyed_hash, "dimension?": int,
          "model": (*stage0_embed.MODELS, "BAAI/bge-small-en-v1.5"), "counter": ("exact", "estimate"),
          "calls_per_turn": int, "ungrouped": int, "seed": int, "rows": [ROW],
          "moments": [{"turn": int, "ungrouped?": bool, "boundary?": ("before", "after"), "models": [{"model": lambda v: isinstance(v, str)
                       and (v in ("other", "unrecorded") or MODEL_ID.fullmatch(v) is not None), "count": int}]}],
          "rule_patterns?": dict.fromkeys(("case_rows", "case_missing", "case_matching", "random_rows", "random_matching"), int)}


def arguments(parser):
    parser.add_argument("--arms", action="store_true")
    parser.add_argument("--vectors", choices=("local", "voyage"), default="local")
    for name in ("model-cache", "local-record", "cache", "tool-args", "rule-patterns"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--recall-timeout", type=float)
    parser.add_argument("--calls-per-turn", type=int, default=3)
    parser.add_argument("--ungrouped", type=int, default=0)
    parser.add_argument("--boundary")


def decoded(value):
    return json.loads(value, object_pairs_hook=stage0.unique) if isinstance(value, str) else value


def tool_allowlist(value):
    if not isinstance(value, dict):
        raise RehearsalError("tool arguments allowlist invalid")
    wrappers = value.get("$wrappers", {})
    keys = {"list_key", "name_key", "arguments_key"}
    if (not isinstance(wrappers, dict) or any(
            not isinstance(spec, dict) or spec.keys() != keys or
            not all(isinstance(v, str) and v for v in spec.values()) for spec in wrappers.values())
            or any(not isinstance(names, list) or not all(type(n) is str for n in names)
                   for name, names in value.items() if name != "$wrappers")):
        raise RehearsalError("tool arguments allowlist invalid")
    return value


def call_parts(name, args):
    if not isinstance(name, str) or not name.strip() or not isinstance(args := decoded(args), dict):
        raise ValueError("invalid call")
    return name, args


def row_calls(raw, wrappers, counts):
    try:
        calls = decoded(raw or "[]")
        if not isinstance(calls, list):
            raise ValueError
    except (ValueError, RecursionError):
        counts["calls_malformed"] += 1
        return
    for j, call in enumerate(calls):
        try:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError
            function = call.get("function", call)
            if not isinstance(function, dict):
                raise ValueError
            name, args = call_parts(function.get("name"), function.get("arguments"))
            spec = wrappers.get(name)
            inner = args.get(spec["list_key"]) if spec is not None else None
            if spec is not None and not isinstance(inner, list):
                raise ValueError
        except (ValueError, RecursionError):
            counts["calls_malformed"] += 1
            continue
        if spec is None:
            counts["calls_seen"] += 1
            yield [j], name, args
            continue
        for k, call in enumerate(inner):
            try:
                if not isinstance(call, dict):
                    raise ValueError
                name, args = call_parts(call.get(spec["name_key"]), call.get(spec["arguments_key"]))
                if name in wrappers:
                    counts["calls_nested"] += 1
                    continue
            except (ValueError, RecursionError):
                counts["calls_malformed"] += 1
                continue
            counts["calls_seen"] += 1
            yield [j, k], name, args


def tool_call_text(name, args, tool_args, counts):
    values = []
    for key in tool_args.get(name, []) if name != "$wrappers" else []:
        if key not in args:
            continue
        value = args[key]
        scalar = (str, int, float, bool)
        if not (type(value) in scalar or isinstance(value, list) and all(type(v) in scalar for v in value)):
            counts["structured_arguments"] += 1
            return None
        full = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        values.append(f"{key}={full[:200]}")
    return " ".join([name, *values])[:800].strip()


def ordinary_calls(conn, turn, tool_args, counts, *, seed, calls_per_turn):
    rows = conn.execute(
        "SELECT a.store_id, a.tool_calls FROM messages a JOIN messages t ON t.store_id = ? "
        "WHERE t.role = 'user' AND a.session_id = t.session_id AND a.role = 'assistant' AND a.store_id > t.store_id "
        "AND a.store_id < COALESCE((SELECT MIN(store_id) FROM messages WHERE session_id=t.session_id "
        "AND role='user' AND store_id>t.store_id), 9223372036854775807) ORDER BY a.store_id", (turn,))
    calls = [(row, pos, name, args) for row, raw in rows
             for pos, name, args in row_calls(raw, tool_args.get("$wrappers", {}), counts)]
    counts["turns_without_calls"] = int(not calls)
    rng = random.Random(f"{seed}:{turn}")
    return [calls[i] for i in sorted(rng.sample(range(len(calls)), min(calls_per_turn, len(calls))))]


def source_row(conn, row):
    return conn.execute("SELECT content, tool_calls FROM messages WHERE store_id=?", (row,)).fetchone() if asof.sqlite_int(row) else None


def rule_counts(conn, cases, patterns, seed):
    ids = {i for case in cases for i in case.get("rule", [])}
    population = [i for (i,) in conn.execute("SELECT store_id FROM messages ORDER BY store_id")]
    sample = random.Random(seed).sample(population, min(500, len(population)))

    def matches(rows):
        return sum(any(p.search(row[0] or "") for p in patterns) for i in rows if (row := source_row(conn, i)))

    found = {i for i in ids if source_row(conn, i)}
    return dict(case_rows=len(found), case_missing=len(ids - found), case_matching=matches(ids), random_rows=len(sample), random_matching=matches(sample))


def member_targets(case):
    return {key: set(case[key]) for key in TARGETS if key in case}


def ranks(moment, hits, targets, *, summaries=False):
    result = dict.fromkeys(targets)
    for rank, hit in enumerate(hits, 1):
        node = hit.get("node_id")
        if summaries and node is not None:
            rows = set(moment.engine._dag.source_message_ids(node, limit=2**63 - 1))
        elif not summaries and node is None:
            rows = {hit.get("store_id", hit.get("row")), *hit.get("duplicate_store_ids", [])}  # copies are one hit
        else:
            continue
        for key, ids in targets.items():
            if result[key] is None and ids & rows:
                result[key] = rank
    return result


def diagnostic(payload, timing, seconds, cut):
    coverage = payload.get("provenance", {}).get("coverage", {})
    return dict(seconds=seconds, timeout=bool(payload.get("timeout") or (timing and timing.timeout)),
                arms_run=[key for key in ("fts", "summary", "chunk") if timing and key in timing.stages],
                coverage={key: coverage[key] for key in ("fts", "summary", "chunk") if coverage.get(key) in COVERAGE},
                fts_runs=list(timing.fts_runs) if timing else [], queries_cut=cut)


class LocalQuery:
    def __init__(self, provider, dimension):
        self.provider, self.dimension = provider, dimension
        self.hits = self.misses = self.cut = 0

    def __getattr__(self, key):
        return getattr(self.provider, key)

    def embed_query(self, text):
        try:
            self.cut += sum(bool(e.overflowing) for e in self.provider._ensure_local().model.tokenizer.encode_batch([text]))
            vector = self.provider.embed_query(text)
            if not stage0_local.valid(vector, self.dimension):
                raise ValueError
        except Exception:
            self.misses += 1
            raise RehearsalError("local query embedding failed") from None
        self.hits += 1
        return vector

    def check(self):
        if self.misses or not self.hits:
            raise RehearsalError("local query embedding did not complete")


class ArmMoment(prompt.Moment):
    def config(self):
        from hermes_lcm.config import LCMConfig

        return LCMConfig(database_path=str(self.db), **self.settings)

    def __enter__(self):
        from hermes_lcm.readonly_store import ReadOnlyVectorStore

        super().__enter__()
        self.engine._vector_store_cls = ReadOnlyVectorStore
        return self

    def __exit__(self, *exc):
        from hermes_lcm.retrieval_core import _reset_vector_store_pool

        _reset_vector_store_pool()
        super().__exit__(*exc)


class Arms:
    def __init__(self, args, conn, counter, cases, sample, stack):
        from hermes_lcm.config import LCMConfig, effective_embedding_model
        from hermes_lcm import embedding_maintenance, embedding_provider, tools

        self.args, self.conn = args, conn
        self.local = args.vectors == "local"
        timeout = LCMConfig().recall_query_timeout_s if args.recall_timeout is None else args.recall_timeout
        if not args.carry_vectors or not math.isfinite(timeout) or timeout <= 0 or min(args.ungrouped, args.calls_per_turn) < 0:
            raise RehearsalError("arms options invalid; carry vectors required")
        if args.boundary:
            try:
                self.boundary = datetime.fromisoformat(args.boundary.replace("Z", "+00:00"))
                if self.boundary.utcoffset() is None or self.boundary.utcoffset().total_seconds() != 0:
                    raise ValueError
                self.boundary = self.boundary.timestamp()
            except (ValueError, OverflowError):
                raise RehearsalError("boundary must be UTC") from None
        else:
            self.boundary = None
        self.seed = sample["options"]["seed"] if sample else 0
        self.keep_out = sample["options"]["keep_out"] if sample else []
        self.record = dict(vectors=args.vectors, recall_timeout=timeout, counter=counter, rows=[], moments=[],
                           calls_per_turn=args.calls_per_turn, ungrouped=args.ungrouped, seed=self.seed)
        if self.local:
            if not all((args.model_cache, args.local_record, args.tool_args, args.rule_patterns)) or args.cache:
                raise RehearsalError("local arms require model cache, local record, tool arguments and rule patterns")
            stack.enter_context(stage0_local.quiet_fds())
            stack.enter_context(patch.dict(os.environ, stage0_local.OFFLINE))
            stack.enter_context(patch.object(socket, "has_ipv6", False))
            model = effective_embedding_model("fastembed", "")
            saved = decoded(args.local_record.read_text())
            if isinstance(saved, dict) and not {"worker_faults", "batches_retried"} <= saved.keys():
                raise RehearsalError("local record predates worker fault reporting; run stage0-local again")
            read.validate(saved, stage0_local.PUBLIC, "local record")
            profiles = conn.execute("SELECT provider, model_name, dim, task, dtype FROM lcm_embedding_profile "
                                    "WHERE active=1 AND archived_at IS NULL").fetchall()
            dim = saved["dimension"]
            if (saved["model"] != model or saved["counter"] != counter or dim <= 0 or len(profiles) != 2 or
                    {tuple(p) for p in profiles} != {("fastembed", model, dim, task, "float32") for task in ("summary", "chunk")}):
                raise RehearsalError("local profile or counter mismatch")
            # The product allows 600 queries a minute; a bare provider allows 60. A guard against cost measures nothing here.
            self.provider = embedding_provider.FastembedProvider(model, cache_dir=args.model_cache,
                                                                 spend_guard=embedding_provider.EmbeddingSpendGuard(max_calls=0))
            loaded = self.provider._ensure_local()
            artifacts = stage0_local.artifact_record(loaded)
            if any(saved[k] != v for k, v in artifacts.items()) or not stage0_local.valid(self.provider.embed_query("memory"), dim):
                raise RehearsalError("local model artifact or dimension mismatch")
            self.record.update(artifacts, label=stage0_local.LABEL, dimension=dim, system_denies_network=os_network.denied())
            stack.enter_context(patch.object(embedding_maintenance, "local_model_state", lambda *_: ("present", "")))
            stack.enter_context(patch.object(tools, "probe_provider_availability", lambda *_: {"available": True}))
            self.tool_args = tool_allowlist(decoded(args.tool_args.read_text()))
            try:
                with args.rule_patterns.open(encoding="utf-8", newline=None) as stream:
                    self.patterns = [re.compile(line.removesuffix("\n")) for line in stream if line.strip()]
            except (ValueError, re.error, OverflowError):
                raise RehearsalError("rule patterns invalid") from None
            self.record["rule_patterns"] = rule_counts(conn, cases, self.patterns, self.seed)
            provider_name, self.chunk_model = "fastembed", model
        else:
            if not args.cache or args.local_record or args.model_cache:
                raise RehearsalError("voyage arms require query cache")
            model, self.chunk_model, _, dimensions, _ = stage0_embed.model_pair(conn)
            with closing(sqlite3.connect((args.cache / "queries.sqlite3").absolute().as_uri() + "?mode=ro", uri=True)) as cache:
                provider, _ = decoded(cache.execute("SELECT config FROM metadata WHERE id=1").fetchone()[0])
            self.cache_info = provider, dimensions
            self.record["query_cache"] = provider  # "stub": made-up query vectors, whose ranks mean nothing
            provider_name = "voyage"
        self.record["model"] = model
        self.settings = dict(embeddings_enabled=True, embedding_provider=provider_name, embedding_model=model,
                             proactive_recall_enabled=True, recall_query_timeout_s=timeout)

    def providers(self):
        model = self.record["model"]
        if self.local:
            return {model: LocalQuery(self.provider, self.record["dimension"])}
        provider, dimensions = self.cache_info
        return {name: stage0_embed.CachedQueries(self.args.cache, name, dim, provider) for name, dim in dimensions.items()}

    @contextmanager
    def observe(self, moment, *, vectors):
        from hermes_lcm import tools

        providers = self.providers() if vectors else {}
        timings, chunks, fts, payloads, pools = [], [], [], [], []  # this recall's own: a timed-out search may still write
        recall, hydrate, text_arm, search = tools.lcm_recall, tools.hydrate_chunk_hits, tools._lcm_recall_fts_arm, tools.run_chunk_knn

        def capture(*args, **kwargs):
            result = recall(*args, **kwargs)
            payloads.append(json.loads(result))
            return result

        def chunk_search(*args, **kwargs):
            result = search(*args, **kwargs)  # as found: the product then drops marked copies
            pools.append((kwargs["knn_limit"], [float(score) for _, score, _ in result]))
            return result

        def chunk_hits(*args, **kwargs):
            result = hydrate(*args, **kwargs)
            chunks.extend(result)
            return result

        def text_hits(*args, **kwargs):
            result = text_arm(*args, **kwargs)
            fts.extend(result[0])
            return result

        started = time.monotonic()
        with ExitStack() as stack:
            stack.enter_context(patch.object(moment.engine._config, "embeddings_enabled", vectors))
            stack.enter_context(patch.object(tools, "lcm_recall", capture))
            stack.enter_context(patch.object(tools, "run_chunk_knn", chunk_search))
            stack.enter_context(patch.object(tools, "hydrate_chunk_hits", chunk_hits))
            stack.enter_context(patch.object(tools, "_lcm_recall_fts_arm", text_hits))
            stack.enter_context(patch.object(tools, "_resolve_recall_provider", lambda *_a, **_kw: providers[self.record["model"]]))
            stack.enter_context(patch.object(tools, "_resolve_recall_chunk_provider", lambda *_a, **_kw: providers[self.chunk_model]))
            token = tools._recall_dispatch_timing.set(timings)
            try:
                yield payloads, chunks, fts, pools
            finally:
                tools._recall_dispatch_timing.reset(token)
        payload = payloads[0] if payloads else {}
        self.diag = diagnostic(payload, timings[0] if timings else None, time.monotonic() - started,
                               sum(getattr(p, "cut", 0) for p in providers.values()))
        if vectors:
            for provider in providers.values():
                missed = provider.misses
                try:
                    provider.check()
                except RehearsalError:
                    reason = ("provider_error" if self.local else "cache_miss") if missed else "vector_not_run"
                    if "reason" not in self.diag or missed:
                        self.diag["reason"] = reason
            vector_arms = {"summary", "chunk"} if self.include == "all" else {"chunk"}
            if any(self.diag["coverage"].get(arm) not in ("full", "bounded", "full_approx") for arm in vector_arms):
                self.diag.setdefault("reason", "no_vectors")
            elif self.include == "verbatim" and self.diag["coverage"]["chunk"] == "bounded":
                self.diag.setdefault("reason", "scan_cut")  # part of the store was not looked at: no measurement
            if re.search(r"readonly|read-only", payload.get("degraded_reason", ""), re.I):
                raise RehearsalError("read-only store refused vector recall")
        elif self.diag["coverage"].get("fts") != "ok":
            self.diag["reason"] = "text_not_run"  # nothing was looked for: never "no hits"
        if payload.get("error"):
            self.diag.setdefault("reason", "recall_error")

    def recall(self, moment, query, case, vectors):
        from hermes_lcm import tools

        self.include = "all"
        with self.observe(moment, vectors=vectors) as (payloads, *_):
            try:
                tools.lcm_recall({"query": query, "include": "all", "limit": 20}, engine=moment.engine)
            except Exception:
                payloads.append({"error": "recall_error"})
        result = dict(self.diag)
        if "reason" not in result:
            hits = payloads[0].get("hits", [])
            targets = member_targets(case)
            result.update(hits=len(hits), message_ranks=ranks(moment, hits, targets),
                          summary_ranks=ranks(moment, hits, targets, summaries=True))
        return result

    def block(self, moment, query, found, targets):
        from hermes_lcm.sidecar_ingest import SIDECAR_SESSION_PREFIX
        from hermes_lcm.tokens import count_message_tokens

        engine = moment.engine
        counters = {name: getattr(engine, f"_proactive_recall_{name}_count") for name in ("injected", "skipped", "timeout", "privacy_error")}
        lines = []
        wrap = engine._wrap_relevant_memories

        def capture(header, items):
            lines.append(len(items))
            return wrap(header, items)

        self.include = "all"
        with self.observe(moment, vectors=True) as (payloads, *_), patch.object(engine, "_wrap_relevant_memories", capture):
            message = engine._build_proactive_recall_message([{"role": "user", "content": query}], "system", set(found.nodes))
        why = next((name for name, before in counters.items() if getattr(engine, f"_proactive_recall_{name}_count") > before), "ineligible")
        why = "privacy" if why == "privacy_error" else why
        hits = []
        if message:  # what the product delivered, also when a reason says that the vectors were not all there
            hits = [h for h in payloads[0]["hits"] if not h.get("from_current_session")
                    and not str(h.get("session_id") or "").startswith(SIDECAR_SESSION_PREFIX) and h.get("node_id") not in found.nodes
                    and float(h.get("score") or 0) >= engine._config.proactive_recall_min_score and (h.get("snippet") or "").strip()][:lines[-1]]
        return dict(self.diag, injected=bool(message),
                    why="vector_failed" if "reason" in self.diag and not message else why, items=len(hits),
                    tokens=count_message_tokens(message) if hits else 0,
                    hit_ranks={key: min((r for r in (ranks(moment, hits, {key: ids})[key],
                                                   ranks(moment, hits, {key: ids}, summaries=True)[key]) if r is not None), default=None)
                               for key, ids in targets.items()})

    def eligible(self, moment, found):
        end = moment.engine._dag.coverage_end(moment.frontier())
        chain, tail = set(moment.chain()), set(found.tail)
        away = {row: session for row, session in moment.conn.execute("SELECT store_id, session_id FROM messages") if row not in tail}
        eligible = {row for row, session in away.items() if session not in chain or (end is not None and row <= end)}
        return eligible, len(away) - len(eligible)

    def changed(self, moment, query, eligible, covered, targets, shown, *, reminder=False):
        from hermes_lcm import tools
        from hermes_lcm.retrieval_core import _lcm_recall_excerpt_expand_hint

        self.include = "verbatim"
        with self.observe(moment, vectors=True) as (payloads, chunks, fts, pools):
            try:
                tools.lcm_recall({"query": query, "include": "verbatim", "limit": 20}, engine=moment.engine)
            except Exception:
                payloads.append({"error": "recall_error"})
        result = dict(self.diag, eligible_with_vector=len(eligible & covered), eligible_without_vector=len(eligible - covered))
        if "reason" in result:
            return result
        limit, found = pools[-1] if pools else (0, [])
        if not found:  # nothing was compared, so there is nothing to be silent about
            return dict(result, reason="no_vectors")
        text_rows = {hit["store_id"] for hit in fts}
        pool = {hit["store_id"] for hit, _ in chunks}
        result["pool"] = dict(limit=limit, chunks=len(found), rows=len(pool), eligible_rows=len(pool & eligible),
                              copies_in_prompt=0, lowest=round(min(found), 4))  # a full pool says nothing about rows below
        candidates, seen, texts, ranked, rules, still = [], set(), {}, [], 0, set()
        for hit, similarity in sorted(chunks, key=lambda pair: -pair[1]):
            row = hit["store_id"]
            if row not in eligible or row in seen:
                continue
            seen.add(row)
            stored = moment.engine._store.get(row)
            text = stored["role"], stored["content"] or ""
            if text in shown:  # the same words are still in the prompt
                result["pool"]["copies_in_prompt"] += 1
                continue
            if text in texts:  # one message stored again is one item
                texts[text]["duplicate_store_ids"].append(row)
                continue
            texts[text] = dict(row=row, duplicate_store_ids=[])
            ranked.append(texts[text])
            rule_like = reminder and any(p.search(text[1]) for p in self.patterns)
            # The first ten; for a reminder also the first ten that state a rule, wherever they stand.
            if len(ranked) > 10 and not (rule_like and rules < 10):
                continue
            when = tools._lcm_recall_event_time(stored).get("event_time")
            try:
                when = (datetime.strptime(when, "%Y-%m-%dT%H:%M:%SZ").strftime("%Y-%m-%d %H:%M UTC") if when else
                        "stored " + time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(float(hit["timestamp"]))) if hit["timestamp"] else "unknown time")
            except (TypeError, ValueError, OSError, OverflowError):
                when = "unknown time"
            snippet = hit["snippet"].strip().replace("\n", " ")
            tokens = prompt.count(f"- [{when}] {snippet} (expand: {_lcm_recall_excerpt_expand_hint(hit)})")
            role = hit["role"] if hit["role"] in ("user", "assistant", "tool", "system") else "other"
            candidate = dict(row=row, rank=len(ranked), role=role, similarity=round(similarity, 4), tokens=tokens)
            if result["coverage"].get("fts") == "ok":
                candidate["text_arm"] = row in text_rows
            if reminder:
                candidate["rule_like"] = rule_like
                rules += rule_like
            candidates.append(candidate)
        for candidate in candidates:
            if copies := ranked[candidate["rank"] - 1]["duplicate_store_ids"]:
                candidate["copies"] = len(copies)
        for key, ids in targets.items():  # a target's words count wherever a copy of them stands
            for i in ids:
                stored = moment.engine._store.get(i) if asof.sqlite_int(i) else None
                text = (stored["role"], stored["content"]) if stored else (None, None)
                if not (text[1] or "").strip():
                    continue
                if text in shown:
                    still.add(key)
                elif text in texts:
                    texts[text]["duplicate_store_ids"].append(i)
        for candidate in candidates:
            item = ranked[candidate["rank"] - 1]
            if named := [key for key, ids in targets.items() if ids & {item["row"], *item["duplicate_store_ids"]}]:
                candidate["targets"] = named
        result.update(candidates=candidates, ranks=ranks(moment, ranked, targets))
        if still:  # not missed: the prompt holds the words of such a row
            result["in_prompt"] = sorted(still)
        return result

    def reminders(self, moment, turn, case, eligible, covered, targets, shown):
        counts = dict.fromkeys(CALLS, 0)
        if not case:
            calls = ordinary_calls(self.conn, turn, self.tool_args, counts, seed=self.seed, calls_per_turn=self.args.calls_per_turn)
        else:
            act = case["act"]
            row = source_row(self.conn, turn if case["trigger"] == "omission" else act)
            if not row:
                return [{"row": act, "position": [], "reason": "missing_action"}], counts
            if case["trigger"] != "tool_call":
                return [self.reminder(moment, turn if case["trigger"] == "omission" else act, [], row[0] or "", eligible, covered, targets, shown)], counts
            calls = [(act, pos, name, args) for pos, name, args in row_calls(row[1], self.tool_args.get("$wrappers", {}), counts)]
            if not calls:
                return [{"row": act, "position": [], "reason": "no_calls"}], counts
        results = []
        for row, pos, name, args in calls:
            if not case and any(lo <= row <= hi or lo <= turn <= hi for lo, hi in self.keep_out):
                results.append(dict(row=row, position=pos, reason="kept_out"))
                continue
            query = tool_call_text(name, args, self.tool_args, counts)
            results.append(self.reminder(moment, row, pos, query, eligible, covered, targets, shown))
        return results, counts

    def reminder(self, moment, row, position, query, eligible, covered, targets, shown):
        entry = dict(row=row, position=position)
        if not (query or "").strip():
            return dict(entry, reason="structured_argument" if query is None else "empty_query")
        return dict(entry, result=self.changed(moment, query, eligible, covered, targets, shown, reminder=True))

    def visit(self, folder, turn, entries, reason=None):
        for entry, case in entries:  # before any refusal: refused cases are counted by trigger too
            if case and "trigger" in case:
                entry["trigger"] = case["trigger"]
        if not self.local:
            entries = [(entry, case) for entry, case in entries if case and case["cohort"] in ("fact", "superseded", "no_answer")]
        if folder is None:
            self.record["rows"].extend(dict(entry, reason=reason) for entry, _ in entries)
            return
        moment = ArmMoment.from_folder(folder)
        moment.settings = self.settings
        base = prompt.Moment.from_folder(folder)
        with clock.at(moment.t_time), moment, base:
            from .chain import tool_lists

            model_counts = Counter()
            for (model,) in moment.conn.execute("SELECT p.model FROM summary_nodes n LEFT JOIN summary_node_provenance p USING(node_id)"):
                model_counts["unrecorded" if not model else model if MODEL_ID.fullmatch(model) else "other"] += 1
            meta = dict(turn=turn, models=[dict(model=m, count=n) for m, n in sorted(model_counts.items())])
            if any(entry.get("ungrouped") for entry, _ in entries):
                meta["ungrouped"] = True
            if self.boundary is not None:
                meta["boundary"] = "before" if moment.t_time < self.boundary else "after"
            self.record["moments"].append(meta)
            covered = stage0_local.covered(moment.conn) if self.local else set()
            tools = tool_lists(base) if self.local else None
            for entry, case in entries:
                self.record["rows"].append(entry)
                if case and meta.get("boundary") == "after":
                    entry["reason"] = "after_boundary"
                    continue
                if not self.local and not case.get("question", "").strip():
                    entry["reason"] = "no_question"
                    continue
                absent = {key: sum(source_row(moment.conn, i) is None for i in ids)
                          for key, ids in member_targets(case or {}).items()}
                if any(absent.values()):  # not in this moment's store: no arm can find it, and a missing rank is no miss
                    entry["absent"] = {key: n for key, n in absent.items() if n}
                query = (source_row(self.conn, entry["turn"])[0] or "") if self.local else ""
                if case and case["cohort"] in ("fact", "superseded", "no_answer"):
                    question = case.get("question", query)
                    entry["reactive"] = dict(query="question" if "question" in case else "turn_message",
                                             text=self.recall(moment, question, case, False), vector=self.recall(moment, question, case, True))
                if not self.local:
                    continue
                case = case or {}
                targets = member_targets(case)
                if not query.strip():  # a turn stored without text; what was asked above stands
                    entry["reason"] = "empty_query"
                    continue
                if "question" in case:  # `cases` describes the prompt with the question; what is pushed is read against this one
                    entry["prompt"] = stage0.visit_case(base, tools, {**case, "question": query}, query, said=True)
                try:  # what is pushed comes with the turn, so its own text takes the room, not a written question
                    found = prompt.evidence(base, {**case, "question": query}, tools)
                    prompt.render(base, found, "A", case, tools["A"])
                except prompt.Refused as exc:
                    entry["reason"] = exc.reason
                    continue
                except Exception:  # noqa: BLE001 - as part 1
                    entry["reason"] = prompt.BROKEN
                    continue
                eligible, entry["neither"] = self.eligible(moment, found)
                shown = {(row["role"], row["content"] or "") for i in found.tail if (row := moment.engine._store.get(i))}
                shown.add(("user", query))  # the turn itself is in the prompt too
                entry["block"] = self.block(moment, query, found, targets)
                entry["changed"] = self.changed(moment, query, eligible, covered, targets, shown)
                if not case or case.get("trigger"):
                    entry["reminders"], entry["calls"] = self.reminders(moment, entry["turn"], case, eligible, covered, targets, shown)
