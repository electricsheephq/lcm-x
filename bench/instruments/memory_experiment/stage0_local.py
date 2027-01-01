"""Offline re-embedding of a private copy through the product's backfill."""

import json
import logging
import math
import multiprocessing as mp
import os
import re
import resource
import signal
import socket
import sqlite3
import struct
import sys
import time
from contextlib import closing, contextmanager, suppress
from hashlib import file_digest, sha256
from importlib.metadata import version
from multiprocessing.connection import wait
from pathlib import Path
from threading import Event, Lock, Thread
from unittest.mock import patch

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError, SocketGuard, private_file, source_store

from . import asof, os_network
from .chain import fixed_counter

LABEL = "default install, local model"
# ONNX Runtime reports to its maker from native code, which SocketGuard cannot see. It reads this switch once, as it loads.
OFFLINE = {"HF_HUB_OFFLINE": "1", "ORT_DISABLE_TELEMETRY": "1"}
POLICY = "conversational"
SLICE = 16  # texts a worker encodes at once
PHASES = (None, "starting", "waiting", "encoding", "socket guard", "sending")
MAX_FAULTS = 20
MAX_RETRIES = 3
TABLES = ("messages", "summary_nodes", "summary_node_provenance", "session_lineage", "message_relations",
          "host_uid_bindings", "lcm_message_copy")
FAILURES = ("worker", "invalid_vector", "backfill")
COUNTS = {"found": int, "embedded": int, "failed": dict.fromkeys(FAILURES, int), "characters": int}
TIMING = {"seconds": read.number, "characters": int}


def class_name(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,60}", value) is not None


def safe_name(value):
    return value if class_name(value) else "other"


FAULT = {"kind": ("error", "ended", "timeout", "parent"), "error": lambda v: v is None or class_name(v),
         "exit": lambda v: v is None or type(v) is int, "during": lambda v: v in PHASES,
         "peak_mb": lambda v: v is None or type(v) is int, "texts": int, "longest": int, "batch": int,
         "seconds": read.number}


def fault_list(value):
    if not isinstance(value, list) or len(value) > MAX_FAULTS:
        return False
    read.validate(value, [FAULT], "worker faults")
    return True


PUBLIC = {"label": (LABEL,), "model": ("BAAI/bge-small-en-v1.5",), "dimension": int,
          "provider": ("fastembed",), "content_policy": (POLICY,), "counter": ("exact", "estimate"), "dtype": ("float32",),
          "versions": dict.fromkeys(("fastembed", "onnxruntime"), lambda v: isinstance(v, str) and
                                    re.fullmatch(r"[0-9][0-9a-zA-Z.+-]{0,40}", v) is not None),
          "model_sha256": read.keyed_hash, "tokenizer_sha256": read.keyed_hash,
          "chunks": {**COUNTS, "cut": int}, "summaries": COUNTS,
          "messages": dict.fromkeys(("local", "source", "both", "local_only", "source_only"), int),
          "first": TIMING, "total": TIMING, "system_denies_network": bool, "projected_seconds": lambda v: v is None or read.number(v),
          "processes": int, "batch_size": int, "time_limit_hours": read.number,
          "worker_faults": fault_list, "batches_retried": lambda v: type(v) is int and 0 <= v <= MAX_RETRIES,
          "tables": {t: {"source": {"count": int, "sha256": read.keyed_hash},
                         "copy": {"count": int, "sha256": read.keyed_hash}, "equal": bool} for t in TABLES},
          "bytes": int, "query_hit": bool, "over_limit": bool, "stopped": lambda v: v in (None, "projection", "time_limit", "backfill")}


def batch_size(processes):
    return 8 * SLICE * processes if processes > 1 else 32  # 32: the product's own size


def arguments(commands):
    parser = commands.add_parser("stage0-local")
    for name in ("store", "work", "out", "model-cache"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--time-limit-hours", type=float, default=2)
    parser.add_argument("--first", type=int, default=5000)
    parser.add_argument("--allow-estimate", action="store_true")


def tables(conn):
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def copy_store(source, db):
    with private_file(db), closing(sqlite3.connect(db)) as conn:
        source.backup(conn)
        present = tables(conn)
        for table in (*reversed(asof.VECTOR_PARENTS), "lcm_embedding_backfill_inflight"):
            if table in present:
                conn.execute(f"DELETE FROM {table}")
        # The claim: a snapshot taken during a live backfill still holds that worker's lease.
        conn.execute("DELETE FROM metadata WHERE substr(key, 1, ?) = ? OR key = 'lcm_embedding_backfill_claim'",
                     (len(asof.CATCHUP), asof.CATCHUP))
        from hermes_lcm.db_bootstrap import drop_trigrams
        drop_trigrams(conn)
        conn.commit()
        conn.execute("VACUUM")


def checksums(conn):
    present = tables(conn)
    result = {}
    for table in TABLES:
        digest, count = sha256(), 0
        if table in present:
            names = asof.columns(conn, "main", table)
            digest.update(repr(names).encode())
            # Order by all columns; include type and a length-delimited representation of each row.
            order = ",".join(str(i + 1) for i in range(len(names)))
            for row in conn.execute(f"SELECT * FROM {table} ORDER BY {order}"):
                digest.update(repr(tuple(row)).encode() + b"\n")
                count += 1
        result[table] = dict(count=count, sha256=digest.hexdigest())
    return result


def covered(conn):
    from hermes_lcm.command import _chunk_current_profile

    conn.row_factory = sqlite3.Row
    profile = _chunk_current_profile(conn)
    if profile is None or not {"lcm_chunk_meta", "lcm_chunk_vectors"} <= tables(conn):
        return set()
    size = profile["dim"] + 4 if profile["dtype"] == "int8" else profile["dim"] * 4
    return {row[0] for row in conn.execute(
        "SELECT DISTINCT m.store_id FROM lcm_chunk_meta m JOIN lcm_chunk_vectors v USING(chunk_id, identity_hash) "
        "JOIN messages ON messages.store_id=m.store_id WHERE m.identity_hash=? AND m.archived=0 AND typeof(v.vec)='blob' AND length(v.vec)=?",
        (profile["identity_hash"], size))}


@contextmanager
def quiet_fds():
    """Native ONNX/worker diagnostics may include private paths."""
    with open(os.devnull, "wb") as sink:
        saved = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(sink.fileno(), fd)
            yield
        finally:
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


def worker(incoming, outgoing, model, cache, parent, state):
    with quiet_fds():
        def sample():
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            state[1] = max(1, math.ceil(rss / (1024**2 if sys.platform == "darwin" else 1024)))

        class WorkerGuard(SocketGuard):
            def audit(self, event, args):
                if event.startswith("socket."):
                    state[2] = 1
                super().audit(event, args)

        try:
            sample()
            with suppress(PermissionError):  # macOS refuses when the priority is already the lowest
                os.nice(10)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT})
            guard = WorkerGuard().install()
            socket.has_ipv6 = False  # see run()
            logging.disable(logging.CRITICAL)

            def watch():
                while os.getppid() == parent:
                    sample()
                    time.sleep(0.1)
                os._exit(1)

            Thread(target=watch, daemon=True).start()
            from bench.instruments.history_card.run import load_cells

            load_cells()
            from hermes_lcm.embedding_provider import EmbeddingProviderError, FastembedProvider, ProviderNotWarmedUp

            provider = FastembedProvider(model, cache_dir=cache)
            try:
                provider._ensure_local()  # still "starting": a fault while the model loads is not the texts'
            except ProviderNotWarmedUp as exc:
                raise (exc.__cause__ or exc)  # the parent has loaded this model: name the real fault
            while True:
                state[0] = 2
                texts = incoming.recv()
                state[0] = 3
                try:
                    vectors = provider._encode_local(texts, query=False)
                except EmbeddingProviderError as exc:
                    # The base error from the local encoder describes a malformed vector response.
                    if type(exc) is EmbeddingProviderError:
                        state[3] = 1
                    raise
                state[0] = 4
                guard.check()
                state[0] = 5
                outgoing.send(vectors)
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                state[3] = 1
            try:
                outgoing.send(safe_name(type(exc).__name__))
            finally:
                os._exit(1)


def fault(kind, texts, *, error=None, child=None, state=None):
    return dict(kind=kind, error=error, exit=child.exitcode if child is not None else None,
                during=PHASES[state[0]] if state is not None else None,
                peak_mb=(state[1] or None) if state is not None else None,
                texts=len(texts), longest=max(map(len, texts), default=0))


class ParallelFault(RehearsalError):
    def __init__(self, rows):
        super().__init__("local worker failed or timed out")
        self.rows = rows


class InvalidVector(RehearsalError):
    pass


class WorkerPool:
    def __init__(self, processes, model, cache):
        self.processes, self.model, self.cache = processes, model, cache
        self.children, self.pipes, self.details = [], [], {}
        self.closed = Event()
        self.lifecycle = Lock()
        self.encoding = Lock()
        self.batch = 0

    def kill(self):
        for child in self.children:
            if child.is_alive():
                child.kill()

    def dispose(self):
        self.kill()
        for child in self.children:
            child.join()
            child.close()
        for send, receive in self.details:
            send.close()
            receive.close()
        self.children.clear()
        self.pipes.clear()
        self.details.clear()

    def restart(self, deadline):
        with self.lifecycle:
            self.dispose()
            if self.closed.is_set() or time.monotonic() >= deadline:
                return False
            ctx = mp.get_context("spawn")
            for _ in range(self.processes):
                # No process-held lock: diagnostics must survive SIGKILL.
                state = ctx.RawArray("q", [1, 0, 0, 0])  # phase, peak MB, socket seen, non-retryable error
                incoming, send = ctx.Pipe(duplex=False)
                receive, outgoing = ctx.Pipe(duplex=False)
                with closing(incoming), closing(outgoing):
                    child = ctx.Process(target=worker, args=(incoming, outgoing, self.model, self.cache, os.getpid(), state), daemon=True)
                    self.details[(send, receive)] = child, state
                    child.start()
                    self.children.append(child)
                    self.pipes.append((send, receive))
                if self.closed.is_set() or time.monotonic() >= deadline:
                    return False
            return True

    def close(self):
        # Interrupts arrive in the main thread, including during a restart in
        # the provider thread. Kill first to wake any blocked send or receive,
        # then wait for its bookkeeping before closing the handles it uses.
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            self.closed.set()
            with self.lifecycle:
                self.kill()
            with self.encoding, self.lifecycle:
                self.dispose()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)

    def encode(self, texts, deadline, dimension, record, limit):
        with self.encoding:
            if self.closed.is_set():
                raise RehearsalError("local worker pool closed")
            self.batch += 1
            started = time.monotonic()

            def remember(rows):
                faults = record["worker_faults"]
                for row in rows:
                    if len(faults) < MAX_FAULTS:
                        faults.append(dict(row, batch=self.batch, seconds=time.monotonic() - started))

            for attempt in range(2):
                try:
                    if attempt and not self.restart(deadline):
                        raise ParallelFault([fault("timeout", [])])
                    return encode_parallel(self.children, self.pipes, texts, deadline,
                                           details=self.details, dimension=dimension)
                except InvalidVector as exc:
                    remember([fault("parent", texts, error=safe_name(type(exc).__name__))])
                    limit.failed = "invalid_vector"
                    raise
                except ParallelFault as exc:
                    rows = exc.rows
                except Exception as exc:
                    rows = ([fault("timeout", texts)] if time.monotonic() >= deadline else
                            [fault("parent", texts, error=safe_name(type(exc).__name__))])
                remember(rows)
                if (attempt or record["batches_retried"] >= MAX_RETRIES or self.closed.is_set() or
                        time.monotonic() >= deadline or
                        any(row["kind"] == "timeout" or row["exit"] in (-signal.SIGINT, -signal.SIGTERM)
                            for row in rows) or any(state[2] or state[3] for _, state in self.details.values())):
                    limit.failed = "worker"
                    raise RehearsalError("local worker failed or timed out") from None
                record["batches_retried"] += 1


@contextmanager
def pool(processes, model, cache):
    workers = WorkerPool(processes, model, cache)
    signals = {signal.SIGINT, signal.SIGTERM}
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    try:
        if processes > 1:
            workers.restart(math.inf)
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        yield workers
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, signals)
        try:
            workers.close()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def encode_parallel(children, pipes, texts, deadline, *, details=None, dimension=0):
    # The model pads a slice to its longest text: hand out slices of similar length, the longest first,
    # and give a worker its next slice when it returns one.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    slices = [order[i:i + SLICE] for i in range(0, len(order), SLICE)]
    # A batch that did not finish keeps the pipes: they may still hold its replies, which a later batch must not read.
    vectors, busy, idle = [None] * len(texts), {}, pipes[:]
    pipes.clear()
    if not idle:
        raise RehearsalError("an earlier batch is unfinished")
    details = details or {}
    all_pipes = idle[:]

    def row(kind, pair, error=None):
        child, state = details.get(pair, (None, None))
        part = busy.get(pair, [])
        return fault(kind, [texts[i] for i in part], child=child, state=state, error=error)

    def timed_out():
        return ParallelFault([row("timeout", pair) for pair in busy] or [fault("timeout", [])])

    def ended(pair):
        child, _ = details.get(pair, (None, None))
        if child is not None:
            child.join(timeout=min(0.1, max(0, deadline - time.monotonic())))
        return row("ended", pair)

    def result(pair, dead=False):
        try:
            reply = pair[1].recv()
        except (EOFError, OSError):
            if time.monotonic() >= deadline:
                raise timed_out() from None
            return ended(pair)
        if time.monotonic() >= deadline:
            raise timed_out()
        if isinstance(reply, str):
            child, _ = details.get(pair, (None, None))
            if child is not None:
                child.join(timeout=min(0.1, max(0, deadline - time.monotonic())))
            return row("error", pair, safe_name(reply))
        if (not isinstance(reply, list) or len(reply) != len(busy[pair]) or
                any(not isinstance(v, list) or not valid(v, dimension or len(v)) for v in reply)):
            raise InvalidVector("local vector invalid")
        if dead:
            return ended(pair)
        for i, vector in zip(busy.pop(pair), reply, strict=True):
            vectors[i] = vector
        idle.append(pair)
        return None

    while slices or busy:
        while slices and idle:
            if time.monotonic() >= deadline:
                raise timed_out()
            pair = idle.pop()
            part = busy[pair] = slices.pop()
            try:
                pair[0].send([texts[i] for i in part])
            except (BrokenPipeError, EOFError):
                if time.monotonic() >= deadline:
                    raise timed_out() from None
                failure = result(pair) if pair[1].poll() else None
                raise ParallelFault([failure or ended(pair)]) from None
        ready = wait([*(pair[1] for pair in busy), *(child.sentinel for child in children)], max(0, deadline - time.monotonic()))
        if not ready or time.monotonic() >= deadline:
            raise timed_out()
        faults = []
        for pair in all_pipes:
            child, _ = details.get(pair, (None, None))
            dead = child is not None and child.sentinel in ready
            if pair[1] in ready or dead and pair[1].poll():
                # A worker may fail before receiving its first slice.
                if pair not in busy:
                    busy[pair] = []
                failure = result(pair, dead=dead)
                if failure is not None:
                    faults.append(failure)
            elif dead:
                faults.append(ended(pair))
        if faults:
            raise ParallelFault(faults)
    pipes.extend(idle)
    return vectors


def valid(vector, dimension):
    return len(vector) == dimension and all(math.isfinite(v) for v in vector) and any(vector)


def artifact_record(model):
    # FastEmbed's underlying ONNX model owns the loaded session and its tokenizer.
    inner = model.model
    path = Path(inner.model._model_path)
    tokenizer = path.parent / "tokenizer.json"
    result = {}
    for key, name in (("model_sha256", path), ("tokenizer_sha256", tokenizer)):
        with name.open("rb") as file:
            result[key] = file_digest(file, "sha256").hexdigest()
    return result


class Limit:
    def __init__(self, deadline):
        self.deadline = deadline
        self.failed = None

    def is_set(self):
        return self.failed is not None or time.monotonic() >= self.deadline


def embed(db, config, args, started, record):
    from hermes_lcm import command, embedding_provider as ep

    limit = Limit(started + args.time_limit_hours * 3600)
    stats = {kind: dict(found=0, embedded=0, failed=dict.fromkeys(FAILURES, 0), characters=0)
             for kind in ("chunks", "summaries")}
    stats["chunks"]["cut"] = 0
    record.update(stats, worker_faults=[], batches_retried=0)
    kind = "chunks"
    dimension = 0
    cache = args.model_cache.resolve()
    with pool(args.processes, config.embedding_model, cache) as workers:
        class Local(ep.FastembedProvider):
            def __init__(self, model, **kwargs):
                super().__init__(model, cache_dir=cache, **kwargs)

            def _encode_local(self, texts, *, query, before_dispatch=None, deadline=None):
                if query or args.processes == 1:
                    vectors = super()._encode_local(texts, query=query, before_dispatch=before_dispatch, deadline=deadline)
                else:
                    if before_dispatch is not None:
                        before_dispatch()
                    vectors = workers.encode(texts, deadline, dimension, record, limit)
                if any(not valid(v, dimension or len(v)) for v in vectors) or len(vectors) != len(texts):
                    limit.failed = "invalid_vector"
                    raise RehearsalError("local vector invalid")
                if not query:
                    if kind == "chunks":
                        tokenizer = self._ensure_local().model.tokenizer
                        stats[kind]["cut"] += sum(bool(e.overflowing) for e in tokenizer.encode_batch(list(texts)))
                    stats[kind]["characters"] += sum(map(len, texts))
                return vectors

        provider = Local(config.embedding_model)
        try:
            model = provider._ensure_local()
        except ep.ProviderNotWarmedUp:
            raise RehearsalError("local model missing; warm it up before running") from None
        record.update(artifact_record(model), versions={name: version(name) for name in ("fastembed", "onnxruntime")})
        # The command reads these settings directly, even with an explicit config.
        with patch.object(ep, "FastembedProvider", Local), patch.object(command, "lcm_env_get",
                lambda key, default=None: str(batch_size(args.processes)) if key == "LCM_EMBEDDING_BACKFILL_BATCH_SIZE" else default):
            registered = command._embedding_register_profiles(config, db, allow_download=False)
            if not isinstance(registered, dict):
                raise RehearsalError("local profile registration failed")
            dimension = record["dimension"] = registered["dim"]
            if dimension != registered["chunk_dim"]:
                raise RehearsalError("local profile dimension mismatch")
            with closing(command.VectorStore(db, config=config)) as store:
                store.ensure_chunk_schema()

            def discover():
                with closing(command._embedding_read_connection(db)) as conn:
                    chunk = command._chunk_current_profile(conn)["identity_hash"]
                    summary = command._embedding_current_profile(conn)["identity_hash"]
                    _, chunks, _ = command._chunk_pending_rows(conn, chunk, POLICY, 2**63 - 1)
                    _, summaries = command._embedding_pending_rows(conn, summary, -1)
                    return {"chunks": [len(row[1]) for row in chunks], "summaries": [len(row[1]) for row in summaries]}

            def backfill(rows):
                if limit.is_set():
                    return
                common = dict(apply=True, limit=rows, retry_uncertain=False, stop_event=limit)
                report = (command._chunk_backfill_run(config, db, policy=POLICY, **common) if kind == "chunks"
                          else command._embedding_backfill_summary_run(config, db, **common))
                if not isinstance(report, dict):
                    raise RehearsalError("local backfill refused")
                failed = len(report["failed"]) + len(report["skipped"])
                if report["error"] or report["uncertain"] or failed:
                    # The provider's outer deadline may have returned just before
                    # its encoder records the fault. Reap it before reading stats.
                    workers.close()
                stats[kind]["embedded"] += report["embedded"]
                stats[kind]["failed"][limit.failed or "backfill"] += failed
                if limit.failed or report["error"] or report["uncertain"] or failed:
                    record["stopped"] = "backfill"
                elif report["embedded"] != rows and not limit.is_set():
                    record["stopped"] = "backfill"

            pending = discover()
            for corpus, lengths in pending.items():
                stats[corpus]["found"] = len(lengths)
            first_started = time.monotonic()
            if pending["chunks"]:
                backfill(min(args.first, len(pending["chunks"])))
            first_seconds = time.monotonic() - first_started
            first_chars = stats["chunks"]["characters"]
            record["first"] = dict(seconds=first_seconds, characters=first_chars)
            pending = discover()
            remaining = sum(sum(lengths) for lengths in pending.values())
            projection = (time.monotonic() - started + remaining * first_seconds / first_chars
                          if first_chars else None)
            record["projected_seconds"] = projection
            if not record["stopped"]:
                if limit.is_set():
                    record["stopped"] = "time_limit"
                elif projection is not None and projection > args.time_limit_hours * 3600:
                    record["stopped"] = "projection"
                else:
                    for kind in ("chunks", "summaries"):
                        if kind == "chunks" and not pending[kind] and stats[kind]["found"]:
                            continue
                        backfill(len(pending[kind]))
                        if record["stopped"] or limit.is_set():
                            break
                    if limit.is_set() and not record["stopped"]:
                        record["stopped"] = "time_limit"
            if not record["stopped"] and (any(discover().values()) or any(
                    s["found"] != s["embedded"] for s in stats.values())):
                raise RehearsalError("local backfill left pending rows")
            return registered["provider"]


def verify_copy(db, config, provider, record, source_checksums, source_covered):
    from hermes_lcm.readonly_store import (ReadOnlyMessageStore, ReadOnlySummaryDAG, ReadOnlyVectorStore,
                                          open_readonly_connection, probe_capabilities)

    with closing(open_readonly_connection(db)) as conn:
        copy_checksums = checksums(conn)
        record["tables"] = {t: dict(source=source_checksums[t], copy=copy_checksums[t],
                                    equal=source_checksums[t] == copy_checksums[t]) for t in TABLES}
        local = covered(conn)
        record["messages"] = dict(local=len(local), source=len(source_covered), both=len(local & source_covered),
                                  local_only=len(local - source_covered), source_only=len(source_covered - local))
        if not all(t["equal"] for t in record["tables"].values()):
            raise RehearsalError("copy content checksum changed")
        dim = record["dimension"]
        for corpus, table in (("chunks", "lcm_chunk_vectors"), ("summaries", "lcm_embedding_vectors")):
            if conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] != record[corpus]["embedded"]:
                raise RehearsalError("local vector count mismatch")
            for (blob,) in conn.execute(f"SELECT vec FROM {table}"):
                if len(blob) != dim * 4 or not valid(struct.unpack(f"<{dim}f", blob), dim):
                    raise RehearsalError("stored local vector invalid")
        caps = probe_capabilities(conn, db)
        asof.check_vectors(conn)
        if not (caps.embeddings and caps.chunks):  # each rebuilt moment makes its own word indexes
            raise RehearsalError("local copy read-only capabilities missing")
    with closing(open_readonly_connection(db)) as conn:
        with closing(ReadOnlyMessageStore(db, conn, config=config, hermes_home=os.environ["HERMES_HOME"],
                                          stem_usable=caps.stem)) as messages:
            first = conn.execute("SELECT min(store_id) FROM messages").fetchone()[0]
            if first is not None and messages.get(first) is None:
                raise RehearsalError("local message read failed")
    with closing(open_readonly_connection(db)) as conn:
        with closing(ReadOnlySummaryDAG(db, conn)) as dag:
            first = conn.execute("SELECT min(node_id) FROM summary_nodes").fetchone()[0]
            if first is not None and dag.get_node(first) is None:
                raise RehearsalError("local summary read failed")
    with closing(ReadOnlyVectorStore(db, config=config)) as store:
        query = provider.embed_query("memory")
        record["query_hit"] = bool(store.knn_chunks(query, k=1) or store.knn(query, k=1))
    if not record["stopped"] and (record["chunks"]["embedded"] or record["summaries"]["embedded"]) and not record["query_hit"]:
        raise RehearsalError("local query returned no hit")


def run(args, guard):
    from hermes_lcm.config import LCMConfig, effective_embedding_model

    if not 1 <= args.processes <= 6 or not math.isfinite(args.time_limit_hours) or args.time_limit_hours <= 0 or args.first < 1:
        raise RehearsalError("local embedding limits invalid")
    started = time.monotonic()
    work, out = (p.parent.resolve() / p.name for p in (args.work, args.out))
    for path in (work, out):
        asof.refuse_output(path, resolve_leaf=False)
        asof.refuse_source_output(path, args.store, args.store.resolve().parent)
        if path.exists() or path.is_symlink():
            raise RehearsalError("the output folder already exists")
    asof.refuse_source_output(work, out / "stage0-local.json", out)
    db = work / "lcm.db"
    config = LCMConfig(database_path=str(db), embeddings_enabled=True, embedding_provider="fastembed",
                       embedding_model=effective_embedding_model("fastembed", ""), embedding_content_policy=POLICY)
    record = dict(label=LABEL, model=config.embedding_model, content_policy=POLICY, provider="fastembed", dtype="float32",
                  processes=args.processes, batch_size=batch_size(args.processes), time_limit_hours=args.time_limit_hours, stopped=None,
                  system_denies_network=os_network.denied())
    # FastEmbed imports urllib3, which opens a socket at import only to look for IPv6; the guard counts any socket.
    with quiet_fds(), patch.dict(os.environ, OFFLINE), patch.object(socket, "has_ipv6", False), \
            fixed_counter(None if args.allow_estimate else "exact", offline=True) as record["counter"], asof.new_output(out), source_store(args.store) as (source, _):
        work.mkdir(mode=0o700)
        copy_store(source, db)
        source_checksums, source_covered = checksums(source), covered(source)
        provider = embed(db, config, args, started, record)
        with closing(sqlite3.connect(db)) as conn:
            if conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise RehearsalError("local copy could not be closed for stage0")
        verify_copy(db, config, provider, record, source_checksums, source_covered)
        if record["stopped"] is None:
            with closing(sqlite3.connect(db)) as conn:
                asof.check_vector_catchup(conn, db)  # what stage0 --carry-vectors will ask of this copy
        record["total"] = dict(seconds=time.monotonic() - started,
                               characters=sum(record[k]["characters"] for k in ("chunks", "summaries")))
        # The limit is there to end a long embedding. A finished copy is not thrown away for its last checks.
        record["over_limit"] = record["total"]["seconds"] > args.time_limit_hours * 3600
        record["bytes"] = db.stat().st_size
        guard.check()
        read.validate(record, PUBLIC, "stage0-local.json")
        with private_file(out / "stage0-local.json") as stream:
            json.dump(record, stream, sort_keys=True, indent=1)
    return record["stopped"] is not None
