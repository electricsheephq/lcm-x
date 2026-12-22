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
from enum import Enum
from hashlib import sha256
from pathlib import Path
from random import Random

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, private_file, source_store

from . import asof, stage0

KEY = "VOYAGE_API_KEY"
PROBE = "A small yellow bird rests on a wooden fence."
KINDS = ("case_query", "turn_message", "tool_call")
# The product accepts arbitrary model strings. Restrict disclosure to its
# enumerated Voyage models (command.py's Voyage pricing table).
MODELS = ("voyage-4-large", "voyage-4", "voyage-4-lite", "voyage-context-4",
          "voyage-context-3", "voyage-3-lite", "voyage-3.5-lite", "voyage-3",
          "voyage-3.5", "voyage-3-large", "voyage-code-3")
# A provider prefix starts a word and has a key's length behind it ("disk-space" is not a key). A secret's name may
# be the end of a longer name (DB_PASSWORD, access_token), and its value may follow in words or in bold.
KEY_PATTERNS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"(?<![a-z0-9])(?:sk-|pa-|gh[opusr]_|github_pat_|glpat-|xox[a-z]-|xapp-|hf_|npm_|AKIA|ASIA|AIza|eyJ)[a-z0-9_-]{12,}",
    r"(?<!\d)\d{6,}:[a-z0-9_-]{30,}",
    r"-----BEGIN [^-\r\n]+-----",
    r"\b(?:Bearer|Basic)\s+[a-z0-9_+/=.-]{12,}",
    r"://[^\s/:@]*:[^\s/@]+@",
    r"""(?<![a-z])(?:password|passwd|passphrase|passcode|pwd|secret|token|(?:api|access|private|secret)[ _-]?key)"""
    r"""["'`*]{0,3}\s*[:=]\s*\S""",
    r"""(?<![a-z])(?:password|passwd|passphrase|passcode|pwd|token|(?:api|access|private|secret)[ _-]?key)"""
    r"""["'`*]{0,3}\s+(?:is|was)\s+\S""",
))
LONG_RUN = re.compile(r"[A-Za-z0-9+/_=-]{40,}|(?<![A-Za-z0-9])[0-9A-Fa-f]{32,}")


class Aside(Enum):
    KEPT_OUT = "kept_out"
    KEY_SHAPED = "key_shaped"
    LONG_RUN = "long_run"
    EMPTY = "empty"
    NOT_EMBEDDED = "not_embedded"
    NOT_INCOMING = "not_incoming"


def exclusion(text):
    if any(pattern.search(text) for pattern in KEY_PATTERNS):
        return Aside.KEY_SHAPED
    if LONG_RUN.search(text):
        return Aside.LONG_RUN
    return None if text else Aside.EMPTY


def selection(conn, cases, sample, keep_out, tool_args):
    """Return (kind, public id, stripped text or Aside), with no outbound row text."""
    tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    items = {}

    def row(i):
        if asof.sqlite_int(i):
            return conn.execute("SELECT role, content, tool_calls FROM messages WHERE store_id=?", (i,)).fetchone()
        return None

    def kept(i):
        return any(first <= i <= last for first, last in keep_out)

    def add(kind, i, value):
        if isinstance(value, str):
            value = value.strip()
            value = exclusion(value) or value
        items[kind, str(i)] = value

    def incoming(i, stored):
        if kept(i):
            return Aside.KEPT_OUT
        if not stored or stored[0] != "user":
            return Aside.NOT_INCOMING
        if not stage0.embedded_row(conn, tables, i):
            return Aside.NOT_EMBEDDED
        return stored[1] or ""

    for i, case in enumerate(cases):
        turn = case["turn"]
        stored = row(turn)
        if case["cohort"] in ("fact", "superseded", "no_answer"):
            query = Aside.KEPT_OUT if kept(turn) else case.get("question")
            add("case_query", i, incoming(turn, stored) if query is None else query)
            continue
        add("turn_message", turn, incoming(turn, stored))
        if case["trigger"] != "tool_call":
            continue
        act = case["act"]
        called = row(act)
        if not called or called[0] != "assistant":
            continue
        try:
            calls = json.loads(called[2] or "[]", object_pairs_hook=stage0.unique)
        except (ValueError, RecursionError):
            continue
        for j, call in enumerate(calls if isinstance(calls, list) else []):
            function = call.get("function", call) if isinstance(call, dict) and call.get("type", "function") == "function" else None
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or not name.strip():
                continue
            try:
                # Require a well-formed argument object; never use its raw string.
                args = function.get("arguments")
                if isinstance(args, str):
                    args = json.loads(args, object_pairs_hook=stage0.unique)
            except (TypeError, ValueError, RecursionError):
                continue
            if not isinstance(args, dict):
                continue
            values = [(key, args[key] if isinstance(args[key], str) else json.dumps(args[key], ensure_ascii=False))
                      for key in tool_args.get(name, []) if key in args]
            tests = [exclusion(value.strip()) for _, value in values]
            tests.append(exclusion(" ".join([name, *(f"{key}={value}" for key, value in values)]).strip()))
            text = " ".join([name, *(f"{key}={value[:200]}" for key, value in values)])[:800]
            tests.append(exclusion(text.strip()))
            reason = next((r for r in (Aside.KEY_SHAPED, Aside.LONG_RUN) if r in tests), None)
            add("tool_call", f"{i}:{j}", Aside.KEPT_OUT if kept(turn) or kept(act) else reason or text)
    for turn in sample:
        add("turn_message", turn, incoming(turn, row(turn)))
    return [(kind, i, value) for (kind, i), value in items.items()]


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
    if len(blob) != dim * 4:
        raise RehearsalError("vector dimension mismatch")
    return list(struct.unpack(f"<{dim}f", blob))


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
    if (path.is_symlink() or not path.is_dir() or stat.S_IMODE(path.stat().st_mode) != 0o700
            or set(path.iterdir()) != {file} or file.is_symlink() or not file.is_file()
            or stat.S_IMODE(file.stat().st_mode) != 0o600 or file.stat().st_nlink != 1):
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
        yield conn


class CachedQueries:
    """The recall provider seam. A miss remains visible after recall degrades."""

    provider_id = "voyage"
    identity_revision_suffix = ""
    last_usage_tokens = 0

    def __init__(self, path, model, dim):
        self.path, self.model_id, self.dim = Path(path), model, dim
        self.misses = 0

    def embed_query_interactive(self, text, *, timeout):
        try:
            with closing(sqlite3.connect((self.path / "queries.sqlite3").absolute().as_uri() + "?mode=ro", uri=True)) as conn:
                row = conn.execute("SELECT vector FROM vectors WHERE model=? AND hash=?",
                                   (self.model_id, digest(text))).fetchone()
            if row is not None:
                return vector_from(row[0], self.dim)
        except (sqlite3.Error, RehearsalError):
            pass
        self.misses += 1
        raise RehearsalError("query not in the cache") from None

    def check(self):
        if self.misses:
            raise RehearsalError("query not in the cache")


FAILURES = ("auth", "rate_limit", "bad_request", "server_error", "network", "timeout", "provider_error")
def STATUS(value):
    return type(value) is int and (value == 0 or 100 <= value <= 599)


MODEL_STATS = {"name": MODELS, "dimension": int, "requests_sent": int, "tokens": int,
               "seconds": dict.fromkeys(("p50", "p95", "max"), read.number)}
FAILURE = {"status": STATUS, "reason": FAILURES, "count": int}
PUBLIC = {"provider": ("voyage", "stub"), "summary_profile": bool, "models": [MODEL_STATS],
          "kinds": {kind: {"found": int, "sent": int, "cached_already": int,
                          "set_aside": {reason.value: int for reason in Aside}, "failed": [FAILURE]} for kind in KINDS}}
PROBE_PUBLIC = {"models": [{"name": MODELS, "status": STATUS, "length": int, "seconds": read.number,
                            "privacy": ("match", "mismatch"), "reason?": FAILURES}]}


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
            if len(vector) != dim or not all(math.isfinite(v) for v in vector):
                raise RehearsalError("vector dimension or value mismatch")
            return vector, status, None, seconds
        guard.check()
        seconds = time.monotonic() - started
        if attempt == retries or not (status == 429 or 500 <= status <= 599):
            return None, status, reason, seconds
        time.sleep(2 ** attempt)


def arguments(commands):
    parser = commands.add_parser("stage0-embed")
    for name in ("store", "out", "cases", "sample", "cache", "tool-args", "keep-out"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("store", "out"))
    parser.add_argument("--provider", choices=("voyage", "stub"), required=True)
    parser.add_argument("--probe", action="store_true")


def inputs(conn, args):
    cases = stage0.cases_from(args.cases)
    keep_out = stage0.ranges(args.keep_out)
    sample = []
    if args.sample:
        record = read.load_public(args.sample, stage0.SAMPLE)
        sample = record["turns"]
        if sample != [turn for group in record["groups"] for turn in group] or record["sha256"] != stage0.digest_ids(record["groups"]):
            raise RehearsalError("ordinary sample mismatch")
        keep_out += record["options"]["keep_out"]
    tool_args = {}
    if args.tool_args:
        tool_args = json.loads(args.tool_args.read_bytes(), object_pairs_hook=stage0.unique)
        if not isinstance(tool_args, dict) or any(not isinstance(names, list) or not all(type(n) is str for n in names)
                                                  for names in tool_args.values()):
            raise RehearsalError("tool arguments allowlist invalid")
    return selection(conn, cases, sample, keep_out, tool_args)


def measure(conn, items, dimensions, provider, stats, guard):
    counts = {kind: dict(found=0, sent=0, cached_already=0, set_aside={r.value: 0 for r in Aside}, failed=[])
              for kind in KINDS}
    queries = defaultdict(list)
    with conn:
        for kind, public_id, value in items:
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
        for text, kinds in queries.items():
            hashed = digest(text)
            row = conn.execute("SELECT vector FROM vectors WHERE model=? AND hash=?", (model, hashed)).fetchone()
            if row is not None:
                vector_from(row[0], dim)
                for kind in kinds:
                    counts[kind]["cached_already"] += 1
                continue
            vector, status, reason, _ = request(model, dim, text, provider, stats[model], guard)
            if vector is not None:
                with conn:
                    conn.execute("INSERT INTO vectors VALUES (?, ?, ?)", (model, hashed, struct.pack(f"<{dim}f", *vector)))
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
    return counts


def model_stats(model, dim, stats):
    times = sorted(stats["times"])
    def percentile(p):
        return times[max(0, math.ceil(len(times) * p) - 1)] if times else 0.0
    return dict(name=model, dimension=dim, requests_sent=stats["requests_sent"], tokens=stats["tokens"],
                seconds=dict(p50=percentile(.5), p95=percentile(.95), max=percentile(1)))


def run(args, guard):
    from hermes_lcm.config import lcm_env

    try:
        if args.provider == "voyage" and lcm_env() is not os.environ:
            raise RehearsalError("routed profile environment refused")
        if args.provider == "stub":
            os.environ.pop(KEY, None)
        if not args.probe and (args.cases is None or args.cache is None):
            raise RehearsalError("cases and cache required")
        out = folder(args.out)
        separate(out, args.store.resolve().parent)
        if out.exists():
            raise RehearsalError("output folder already exists")
        with source_store(args.store) as (conn, _):
            _, _, summary, dimensions, privacy = model_pair(conn, probe=args.probe)
            stats = {model: dict(requests_sent=0, tokens=0, times=[]) for model in dimensions}
            if args.probe:
                models = []
                for model, dim in dimensions.items():
                    vector, status, reason, seconds = request(model, dim, PROBE, args.provider, stats[model], guard,
                                                              retries=0)
                    models.append(dict(name=model, status=status, length=len(vector or []), seconds=seconds,
                                       privacy=privacy[model], **({"reason": reason} if reason else {})))
                record, schema = {"models": models}, PROBE_PUBLIC
            else:
                cache = folder(args.cache)
                separate(cache, args.store.resolve().parent)
                separate(cache, out)
                items = inputs(conn, args)
                with cache_file(cache, args.provider, dimensions) as saved:
                    counts = measure(saved, items, dimensions, args.provider, stats, guard)
                record = dict(provider=args.provider, summary_profile=summary, kinds=counts,
                              models=[model_stats(m, d, stats[m]) for m, d in dimensions.items()])
                schema = PUBLIC
        guard.check()
    finally:
        os.environ.pop(KEY, None)
    read.validate(record, schema, "stage0-embed.json")
    with asof.new_output(out), private_file(out / "stage0-embed.json") as stream:
        json.dump(record, stream, indent=1, sort_keys=True)
    return record
