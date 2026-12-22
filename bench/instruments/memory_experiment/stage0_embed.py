"""Collect approved queries, embed them once, and serve them offline."""

import fcntl
import json
import math
import os
import re
import sqlite3
import stat
import struct
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from random import Random

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file, source_store

from . import asof, stage0
from .embed_selection import (
    Aside, KINDS, collect_selection, tool_allowlist,
    exclusion as exclusion, ordinary_calls as ordinary_calls, selection as selection, tool_call_text as tool_call_text,
)

KEY = "VOYAGE_API_KEY"
PROBE = "A small yellow bird rests on a wooden fence."
# The product accepts arbitrary model strings. Restrict disclosure to its
# enumerated Voyage models (command.py's Voyage pricing table).
MODELS = ("voyage-4-large", "voyage-4", "voyage-4-lite", "voyage-context-4",
          "voyage-context-3", "voyage-3-lite", "voyage-3.5-lite", "voyage-3",
          "voyage-3.5", "voyage-3-large", "voyage-code-3")


def model_pair(conn, *, probe=False):
    """Return the summary config model, chunk model, dimensions and privacy checks.

    Part 3 must use the first model as LCMConfig.embedding_model.
    """
    from hermes_lcm.embedding_provider import default_chunk_model
    from hermes_lcm.ingest_policy import embedding_privacy_revision
    from hermes_lcm.config import LCMConfig

    profiles = {}
    try:
        rows = conn.execute("SELECT task, provider, model_name, dim, revision FROM lcm_embedding_profile "
                            "WHERE active=1 AND archived_at IS NULL").fetchall()
    except sqlite3.OperationalError:
        raise RehearsalError("no active chunk profile") from None
    dimensions, privacy = {}, {}
    for task, provider, model, dim, revision in rows:
        corpus = task.removesuffix("+prefix")
        if corpus not in ("summary", "chunk"):
            continue
        if corpus in profiles or provider != "voyage" or model not in MODELS or type(dim) is not int or not 1 <= dim <= 4096:
            raise RehearsalError("unsupported active profile")
        if model in dimensions and dimensions[model] != dim:
            raise RehearsalError("profile dimensions disagree")
        profiles[corpus] = model
        dimensions[model] = dim
        valid = revision == embedding_privacy_revision(LCMConfig()) and task == corpus
        privacy[model] = "match" if valid and privacy.get(model) != "mismatch" else "mismatch"
    if "chunk" not in profiles:
        raise RehearsalError("no active chunk profile")
    summary = profiles.get("summary", profiles["chunk"])
    chunk = default_chunk_model("voyage", summary)
    if chunk != profiles["chunk"]:
        raise RehearsalError("profile model pair mismatch")
    if not probe and "mismatch" in privacy.values():
        raise RehearsalError("profile privacy revision mismatch")
    return summary, chunk, "summary" in profiles, dimensions, privacy


def digest(text):
    return sha256(text.strip().encode("utf-8")).hexdigest()


def vector_from(blob, dim):
    if not isinstance(blob, bytes) or len(blob) != dim * 4:
        raise RehearsalError("vector dimension mismatch")
    vector = list(struct.unpack(f"<{dim}f", blob))
    if not all(math.isfinite(v) for v in vector) or not any(vector):
        raise RehearsalError("vector value invalid")
    return vector


def vector_bytes(vector, minimum, expected):
    size = len(vector)
    if size < minimum or (expected and size != expected):
        raise RehearsalError("vector dimension mismatch")
    try:
        blob = struct.pack(f"<{size}f", *vector)
    except (OverflowError, TypeError, struct.error):
        raise RehearsalError("vector value invalid") from None
    vector_from(blob, size)
    return blob


def folder(path):
    resolved = path.parent.resolve() / path.name
    asof.refuse_output(resolved, resolve_leaf=False)
    if resolved.is_symlink():
        raise RehearsalError("output folder is a symlink")
    return resolved


def separate(path, other):
    asof.refuse_source_output(path, other / "-", other)


@contextmanager
def locked_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RehearsalError("cache is in use") from None
        yield
    finally:
        os.close(fd)


@contextmanager
def cache_file(path, provider, dimensions):
    file = path / "queries.sqlite3"
    new = not path.exists()
    if new:
        path.mkdir(mode=0o700)
        with private_file(file):
            pass
    journal = path / "queries.sqlite3-journal"
    if (path.is_symlink() or not path.is_dir() or stat.S_IMODE(path.stat().st_mode) != 0o700
            or not {file} <= set(path.iterdir()) <= {file, journal}
            or any(entry.is_symlink() or not entry.is_file() or entry.stat().st_nlink != 1
                   or stat.S_IMODE(entry.stat().st_mode) != 0o600 for entry in path.iterdir())):
        raise RehearsalError("cache is not a private query cache")
    with locked_cache(path), closing(sqlite3.connect(file)) as conn:
        config = json.dumps([provider, dimensions], sort_keys=True)
        if new:
            conn.executescript("""
                CREATE TABLE metadata (id INTEGER PRIMARY KEY, config TEXT NOT NULL);
                CREATE TABLE vectors (model TEXT, hash TEXT, vector BLOB NOT NULL, PRIMARY KEY(model, hash));
                CREATE TABLE queries (kind TEXT, public_id TEXT, hash TEXT, reason TEXT, PRIMARY KEY(kind, public_id));
            """)
            with conn:
                conn.execute("INSERT INTO metadata VALUES (1, ?)", (config,))
        else:
            if conn.execute("SELECT config FROM metadata WHERE id=1").fetchone() != (config,):
                raise RehearsalError("cache configuration mismatch")
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS response_dimensions (model TEXT PRIMARY KEY, dimension INTEGER NOT NULL)")
            # Caches written before reduced dimensions were supported contain profile-sized vectors.
            for model, dim in dimensions.items():
                if conn.execute("SELECT 1 FROM vectors WHERE model=? LIMIT 1", (model,)).fetchone():
                    conn.execute("INSERT OR IGNORE INTO response_dimensions VALUES (?, ?)", (model, dim))
        yield conn


def response_dimension(conn, model, minimum):
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='response_dimensions'").fetchone():
        return minimum
    row = conn.execute("SELECT dimension FROM response_dimensions WHERE model=?", (model,)).fetchone()
    if row is None:
        return 0
    if type(row[0]) is not int or row[0] < minimum:
        raise RehearsalError("cache response dimension invalid")
    return row[0]


class CachedQueries:
    """The recall provider seam. A miss remains visible after recall degrades."""

    provider_id = "voyage"
    identity_revision_suffix = ""
    last_usage_tokens = 0

    def __init__(self, path, model, dim, provider):
        self.path, self.model_id, self.dim = Path(path), model, dim
        try:
            with closing(self.connect()) as conn:
                row = conn.execute("SELECT config FROM metadata WHERE id=1").fetchone()
                saved_provider, dimensions = json.loads(row[0])
                if provider not in ("voyage", "stub") or provider != saved_provider or dimensions[model] != dim:
                    raise ValueError("configuration mismatch")
                self.response_dim = response_dimension(conn, model, dim)
        except (sqlite3.Error, ValueError, TypeError, KeyError, RehearsalError):
            raise RehearsalError("cache configuration mismatch") from None
        self.hits = self.misses = 0

    def connect(self):
        return sqlite3.connect((self.path / "queries.sqlite3").absolute().as_uri() + "?mode=ro", uri=True)

    def embed_query_interactive(self, text, *, timeout):
        try:
            with closing(self.connect()) as conn:
                row = conn.execute("SELECT vector FROM vectors WHERE model=? AND hash=?",
                                   (self.model_id, digest(text))).fetchone()
            if row is not None and self.response_dim:
                vector = vector_from(row[0], self.response_dim)
                self.hits += 1
                return vector
        except (sqlite3.Error, RehearsalError):
            pass
        self.misses += 1
        raise RehearsalError("query not in the cache") from None

    def check(self):
        hits, misses = self.hits, self.misses
        self.hits = self.misses = 0
        if misses:
            raise RehearsalError("query not in the cache")
        if not hits:
            raise RehearsalError("query cache was not used")


FAILURES = ("auth", "rate_limit", "bad_request", "server_error", "network", "timeout", "provider_error", "invalid_vector")


def STATUS(value):
    return type(value) is int and (value == 0 or 100 <= value <= 599)


MODEL_STATS = {"name": MODELS, "dimension": int, "response_dimension": int, "requests_sent": int, "tokens": int,
               "seconds": dict.fromkeys(("p50", "p95", "max"), read.number)}
FAILURE = {"status": STATUS, "reason": FAILURES, "count": int}
DECISIONS = ("send", *(reason.value for reason in Aside))
CALL_STATS = {"tool_call": dict.fromkeys(("calls_seen", "calls_malformed"), int),
              "ordinary_tool_call": dict.fromkeys(("calls_seen", "calls_malformed", "turns_without_calls"), int)}
PUBLIC = {"provider": ("voyage", "stub"), "summary_profile": bool, "models": [MODEL_STATS],
          "selection_sha256": read.keyed_hash,
          "kinds": {kind: {"found": int, "sent": int, "cached_already": int,
                          "set_aside": {reason.value: int for reason in Aside}, "failed": [FAILURE],
                          **CALL_STATS.get(kind, {})} for kind in KINDS}}
LIST_PUBLIC = {"selection_sha256": read.keyed_hash, "scored_cases": int,
               "cases_without_query": [int], "cases_without_query_count": int,
               "items": [{"kind": KINDS, "public_id": lambda v: isinstance(v, str) and
                          re.fullmatch(r"-?[0-9]+(?::[0-9]+(?:\.[0-9]+)?)?", v) is not None,
                          "row_id": lambda v: v is None or type(v) is int, "decision": DECISIONS}],
               "kinds": {kind: {**dict.fromkeys(DECISIONS, int), **CALL_STATS.get(kind, {})} for kind in KINDS}}
PROBE_PUBLIC = {"models": [{"name": MODELS, "status": STATUS, "length": int, "seconds": read.number,
                            "requests_sent": int, "dimension": int, "privacy": ("match", "mismatch"),
                            "reason?": FAILURES}]}


def request(model, dim, text, provider, stats, guard, *, retries=3):
    """A fresh product provider for each attempt, so the breaker cannot skip later texts."""
    from hermes_lcm import embedding_provider as ep

    if provider == "stub":
        rng = Random(f"{model}:{digest(text)}")
        stats["requests_sent"] += 1
        stats["times"].append(0.0)
        return [rng.uniform(-1, 1) for _ in range(dim)], 200, None, 0.0
    status = 0

    def transport(**kwargs):
        nonlocal status
        status = 0
        stats["requests_sent"] += 1
        response = ep._default_http_transport(**kwargs)
        status = response.status if STATUS(response.status) else 0
        return response

    for attempt in range(retries + 1):
        status = 0
        client = ep.VoyageProvider(model, transport=transport)
        started = time.monotonic()
        try:
            vector = client.embed_query_interactive(text, timeout=8.0)
        except ep.VoyageError as error:
            reason = error.kind if error.kind in FAILURES else "provider_error"
            status = error.status_code if STATUS(error.status_code) else status
        except Exception:
            reason = "provider_error"
        else:
            seconds = time.monotonic() - started
            guard.check()
            stats["times"].append(seconds)
            stats["tokens"] += max(0, client.last_usage_tokens)
            return vector, status, None, seconds
        guard.check()
        seconds = time.monotonic() - started
        if reason == "auth" or attempt == retries or not (status == 429 or 500 <= status <= 599):
            return None, status, reason, seconds
        time.sleep(2 ** attempt)


def arguments(commands):
    parser = commands.add_parser("stage0-embed")
    for name in ("store", "out", "cases", "sample", "cache", "tool-args", "keep-out"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("store", "out"))
    parser.add_argument("--provider", choices=("voyage", "stub"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--list", action="store_true")
    parser.add_argument("--calls-per-turn", type=int, default=3)
    parser.add_argument("--expect-selection")


def inputs(conn, args):
    cases = stage0.cases_from(args.cases)
    keep_out = stage0.ranges(args.keep_out)
    sample, seed = [], 0
    if args.sample:
        record = read.load_public(args.sample, stage0.SAMPLE)
        sample = record["turns"]
        if sample != [turn for group in record["groups"] for turn in group] or record["sha256"] != stage0.digest_ids(record["groups"]):
            raise RehearsalError("ordinary sample mismatch")
        keep_out += record["options"]["keep_out"]
        seed = record["options"]["seed"]
    tool_args = {}
    if args.tool_args:
        tool_args = json.loads(args.tool_args.read_bytes(), object_pairs_hook=stage0.unique)
        tool_allowlist(tool_args)
    items, call_stats = collect_selection(conn, cases, sample, keep_out, tool_args,
                                          seed=seed, calls_per_turn=args.calls_per_turn)
    return cases, items, call_stats


def selection_record(cases, items, call_stats):
    decisions = {(kind, public_id): value.value if isinstance(value, Aside) else "send"
                 for kind, public_id, _, value in items}
    rows = [(kind, public_id, row_id, decisions[kind, public_id]) for kind, public_id, row_id, _ in items]
    # The hash also binds each text: a changed question or argument allowlist needs a new approval.
    bound = [(*row, digest(item[3]) if row[3] == "send" else None) for row, item in zip(rows, items, strict=True)]
    kinds = {kind: {**dict.fromkeys(DECISIONS, 0), **call_stats.get(kind, {})} for kind in KINDS}
    for kind, _, _, decision in rows:
        kinds[kind][decision] += 1
    lost = []
    for i, case in enumerate(cases):
        if case["cohort"] in ("fact", "superseded", "no_answer"):
            missing = decisions["case_query", str(i)] != "send"
        else:
            missing = decisions["turn_message", str(case["turn"])] != "send"
            if case["trigger"] == "tool_call":
                calls = [d for (kind, public_id), d in decisions.items()
                         if kind == "tool_call" and public_id.startswith(f"{i}:")]
                missing |= not calls or any(d != "send" for d in calls)
        if missing:
            lost.append(i)
    return dict(selection_sha256=sha256(json.dumps(bound, separators=(",", ":")).encode()).hexdigest(),
                items=[dict(kind=k, public_id=i, row_id=r, decision=d) for k, i, r, d in rows], kinds=kinds,
                scored_cases=len(cases), cases_without_query=lost, cases_without_query_count=len(lost))


def measure(conn, items, call_stats, dimensions, provider, stats, guard):
    counts = {kind: dict(found=0, sent=0, cached_already=0, set_aside={r.value: 0 for r in Aside}, failed=[],
                         **call_stats.get(kind, {})) for kind in KINDS}
    queries = defaultdict(list)
    with conn:
        for kind, public_id, _, value in items:
            count = counts[kind]
            count["found"] += 1
            if isinstance(value, Aside):
                count["set_aside"][value.value] += 1
                entry = (None, value.value)
            else:
                queries[value].append(kind)
                entry = (digest(value), None)
            conn.execute("INSERT OR REPLACE INTO queries VALUES (?, ?, ?, ?)", (kind, public_id, *entry))
    for model, dim in dimensions.items():
        stats[model]["response_dimension"] = response_dimension(conn, model, dim)
    for model, dim in dimensions.items():
        for text, kinds in queries.items():
            hashed = digest(text)
            row = conn.execute("SELECT vector FROM vectors WHERE model=? AND hash=?", (model, hashed)).fetchone()
            expected = stats[model]["response_dimension"]
            if row is not None and expected:
                try:
                    vector_from(row[0], expected)
                except RehearsalError:
                    pass
                else:
                    for kind in kinds:
                        counts[kind]["cached_already"] += 1
                    continue
            vector, status, reason, _ = request(model, dim, text, provider, stats[model], guard)
            if vector is not None:
                try:
                    blob = vector_bytes(vector, dim, expected)
                except RehearsalError:
                    reason = "invalid_vector"
                else:
                    with conn:
                        conn.execute("INSERT OR IGNORE INTO response_dimensions VALUES (?, ?)", (model, len(vector)))
                        conn.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", (model, hashed, blob))
                    stats[model]["response_dimension"] = len(vector)
            for kind in kinds:
                if reason is None:
                    counts[kind]["sent"] += 1
                else:
                    failures = counts[kind]["failed"]
                    entry = next((f for f in failures if f["status"] == status and f["reason"] == reason), None)
                    if entry is None:
                        failures.append(dict(status=status, reason=reason, count=1))
                    else:
                        entry["count"] += 1
            if reason in ("auth", "invalid_vector"):
                return counts
    return counts


def model_stats(model, dim, stats):
    times = sorted(stats["times"])
    def percentile(p):
        return times[max(0, math.ceil(len(times) * p) - 1)] if times else 0.0
    return dict(name=model, dimension=dim, response_dimension=stats["response_dimension"],
                requests_sent=stats["requests_sent"], tokens=stats["tokens"],
                seconds=dict(p50=percentile(.5), p95=percentile(.95), max=percentile(1)))


def totals(record):
    if "items" in record:
        return 0, sum(item["decision"] != "send" for item in record["items"]), 0
    if "kinds" not in record:
        return sum("reason" not in model for model in record["models"]), 0, sum("reason" in model for model in record["models"])
    kinds = record["kinds"].values()
    return (sum(k["sent"] for k in kinds), sum(sum(k["set_aside"].values()) for k in kinds),
            sum(f["count"] for k in kinds for f in k["failed"]))


def run(args, guard):
    from hermes_lcm.config import lcm_env

    try:
        if args.provider == "voyage" and not args.list and lcm_env() is not os.environ:
            raise RehearsalError("routed profile environment refused")
        if args.provider != "voyage":
            os.environ.pop(KEY, None)
        if args.calls_per_turn < 0:
            raise RehearsalError("calls per turn must be nonnegative")
        if args.list:
            if args.provider is not None or args.cache is not None or args.cases is None or args.expect_selection is not None:
                raise RehearsalError("selection list requires cases and no provider or cache")
        elif args.provider is None or (not args.probe and (args.cases is None or args.cache is None)):
            raise RehearsalError("provider, cases and cache required")
        elif args.provider == "voyage" and not args.probe and not read.keyed_hash(args.expect_selection):
            raise RehearsalError("approved selection hash required")
        out = folder(args.out)
        separate(out, args.store.resolve().parent)
        if out.exists():
            raise RehearsalError("output folder already exists")
        with source_store(args.store) as (conn, _):
            if args.list:
                cases, items, call_stats = inputs(conn, args)
                record, schema = selection_record(cases, items, call_stats), LIST_PUBLIC
            else:
                _, _, summary, dimensions, privacy = model_pair(conn, probe=args.probe)
                stats = {model: dict(requests_sent=0, tokens=0, times=[]) for model in dimensions}
                if args.probe:
                    models = []
                    for model, dim in dimensions.items():
                        vector, status, reason, seconds = request(model, dim, PROBE, args.provider, stats[model], guard, retries=0)
                        if vector is not None:
                            try:
                                vector_bytes(vector, dim, 0)
                            except RehearsalError:
                                reason = "invalid_vector"
                        models.append(dict(name=model, status=status, length=len(vector or []), dimension=dim, seconds=seconds,
                                           requests_sent=stats[model]["requests_sent"],
                                           privacy=privacy[model], **({"reason": reason} if reason else {})))
                        if reason in ("auth", "invalid_vector"):
                            break
                    record, schema = {"models": models}, PROBE_PUBLIC
                else:
                    cache = folder(args.cache)
                    separate(cache, args.store.resolve().parent)
                    separate(cache, out)
                    cases, items, call_stats = inputs(conn, args)
                    selected = selection_record(cases, items, call_stats)
                    selection_sha = selected["selection_sha256"]
                    if args.expect_selection is not None and args.expect_selection != selection_sha:
                        raise RehearsalError("selection hash mismatch")
                    with cache_file(cache, args.provider, dimensions) as saved:
                        counts = measure(saved, items, call_stats, dimensions, args.provider, stats, guard)
                    record = dict(provider=args.provider, summary_profile=summary, kinds=counts,
                                  selection_sha256=selection_sha,
                                  models=[model_stats(m, d, stats[m]) for m, d in dimensions.items()])
                    schema = PUBLIC
        guard.check()
    finally:
        os.environ.pop(KEY, None)
    read.validate(record, schema, "stage0-embed.json")
    with asof.new_output(out), private_file(out / "stage0-embed.json") as stream:
        json.dump(record, stream, indent=1, sort_keys=True)
    return record
