"""Set-up V: A whose recall also searches by meaning, with the vectors of the local model. The model is the one Eva named;
it is loaded from the folder the caller gives, without a download and without the network, in the gate's tool process alone
(``gate_server``). This module holds what the run settles before its first session and what the tool process proves in each."""

import json
import os
import secrets
import signal
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal import read
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import asof, prompt

MODEL = "BAAI/bge-small-en-v1.5"
LOAD_SECONDS = 120.0  # the most a session's first call, or its end without one, waits for the model; a later call never does
UNKNOWN = "unknown"  # ``without_vectors`` of a session whose gate said neither that it had its vectors nor that it had none
FILES = ("model_sha256", "tokenizer_sha256")
ARMS = ("summary", "chunk")  # recall's two searches by meaning
WITH = ("full", "full_approx", "bounded")  # what recall says of one that ran over vectors
# How recall words the query's embedding at its time limit: ended by it, no free worker for as long as it lasts, or the pause
# after two of these in a row (recall's own fault stops the session before any pause; only two faults of lcm_grep could hide).
OVER = ("operation deadline exceeded", "worker capacity exhausted", "embedding circuit is cooling down")


class NoVectors(RuntimeError):
    """The tool process of V has no vectors, or a recall ran without them: the session fails."""


def searched(answer, limit, seconds):
    """What one answer of recall says of its search, and whether the product's time limit cut it, however it says so (such
    a call is counted with the other searches out of time): "by meaning"; "late", cut before anything was scored by meaning
    or before one of the two searches was done; None, a call refused for its arguments, which searched nothing; else
    "without". ``limit``: recall's own, in seconds; ``seconds``: what the call took, asked only where the answer names no
    time: a read of the hits that was interrupted at the limit and one interrupted by a fault have the same words."""
    try:
        found = json.loads(answer)
        told = found.get("provenance", {})
        coverage, elapsed = told.get("coverage", {}), told.get("elapsed_ms", {}).get("total")
    except (ValueError, AttributeError, RecursionError):
        return "without", False
    ran, reason = {arm: coverage[arm] for arm in ARMS if arm in coverage}, str(found.get("degraded_reason"))
    late = found.get("timeout") is True or any(words in reason for words in OVER) or "bounded" in ran.values() or (
        "none" in ran.values() and (elapsed >= limit * 1000 if elapsed is not None else
                                    "arm failed: interrupted" in reason and seconds >= limit))
    if ran and all(value in WITH for value in ran.values()) and any(  # V sets no other bound than the time; a bounded
            value != "bounded" or arm in told.get("arms_run", ()) for arm, value in ran.items()):  # one may have no hits
        return "by meaning", late
    if late:
        return "late", True
    return None if "error" in found and not str(found["error"]).startswith("Error executing") else "without", False


def saved_model(local_record):
    """What stage0-local's record says of the model that embedded the store; refused when it is of another model
    (its own list of fields allows this one alone) or of a run that stopped."""
    from . import stage0_local

    saved = read.load_public(Path(local_record), stage0_local.PUBLIC)
    if saved["stopped"] is not None:
        raise RehearsalError("set-up V: stage0-local's record is of a run that stopped")
    return saved


def check_store(folder, entry, saved):
    """A moment of stage 1 holds this model's vectors for all it keeps, by the product's own test of them."""
    from hermes_lcm.readonly_store import open_readonly_connection

    db = Path(folder) / asof.STORE
    wanted = {("fastembed", MODEL, saved["dimension"], task, "float32") for task in ARMS}
    if not entry.get("vector_counts"):
        raise RehearsalError("set-up V: stage 1's store holds no vectors; embed it and build it with --carry-vectors")
    with closing(open_readonly_connection(db)) as conn:
        profiles = {tuple(row) for row in conn.execute("SELECT provider, model_name, dim, task, dtype FROM lcm_embedding_profile "
                                                       "WHERE active = 1 AND archived_at IS NULL")}
        if profiles != wanted or not all(conn.execute(f"SELECT 1 FROM {table} s WHERE {asof.VECTOR_PARENTS[table]} LIMIT 1").fetchone()
                                         for table in ("lcm_embedding_vectors", "lcm_chunk_vectors")):  # one of each search
            raise RehearsalError("set-up V: a moment does not hold the local model's vectors")
        asof.check_vector_catchup(conn, db)


def settled(moments, model_cache, local_record):
    """What V needs, checked before the run has a folder: the local model's folder, stage0-local's record of it, and its
    vectors in every moment asked ((folder, its entry in stage 1's record) each). Returns what the run is bound to."""
    if model_cache is None or local_record is None:
        raise RehearsalError("set-up V needs the local model's folder and stage0-local's record (--model-cache, --local-record)")
    saved = saved_model(local_record)
    for folder, entry in moments:
        check_store(folder, entry, saved)
    return {"model": MODEL, **{key: saved[key] for key in FILES}}


def started(vectors, folder, session, python):
    """One start of the tool process on one moment, before the first session: it must load the very model that embedded the
    store, without the network, and find the store's vectors its own."""
    from .claude_route import private_write

    place = Path(session["private"]) / f"vectors-{secrets.token_hex(6)}.json"
    private_write(place, json.dumps({**session, "folder": str(folder), "vectors": vectors, "only_load": True,
                                     "log": str(place.with_suffix(".jsonl"))}))
    try:
        done = subprocess.run([python, "-I", "-B", str(Path(__file__).with_name("gate_server.py")), str(place)],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=LOAD_SECONDS)
    except subprocess.TimeoutExpired:
        raise RehearsalError("set-up V: the tool process did not load the local model in time") from None
    finally:
        place.unlink()
    if done.returncode:
        raise RehearsalError("set-up V: the tool process could not load the local model that embedded the store")


class Loading:
    """The model and the store's vectors, loaded in the tool process beside its first answers, so that the command line
    never waits for them; only a first call that comes before they are there does, or the end of a session that made none,
    and says how long (``waited``)."""

    def __init__(self, spec, log):
        self.spec, self.log, self.store, self.settled = spec, log, None, False
        self.thread = threading.Thread(target=self._load, daemon=True)

    def _load(self):
        from hermes_lcm.mcp_reader import StoreReader
        from hermes_lcm.readonly_store import open_readonly_connection

        from .stage0_local import artifact_record

        given, cause = self.spec["vectors"], "NoVectors"
        try:
            moment = prompt.Moment.from_folder(self.spec["folder"])
            store = StoreReader(moment.db, moment.home, config=moment.config(vectors=True), environ={})
            store._prewarm_provider()  # local files only; also marks the model present for this process
            if store._provider is not None and artifact_record(store._provider._ensure_local()) == {key: given[key] for key in FILES}:
                with closing(open_readonly_connection(moment.db)) as conn:
                    if store._embedding_gate(conn)[0]:
                        self.store = store
        except Exception as error:  # noqa: BLE001 - the session fails; the cause is a type name only
            cause = type(error).__name__
        self.log({"vectors": True} if self.store is not None else
                 {"stop": "gate error", "cause": cause, "call": None, "tool": None, "without_vectors": 1})

    def settle(self):
        """Wait once until the load has said how it ended; the wait is logged and is no part of the session's time."""
        if self.settled:
            return
        self.settled, started = True, time.monotonic()
        self.log({"waits_since": started})  # the clock of the machine, the same in every process of it
        self.thread.join(LOAD_SECONDS)
        self.log({"waited": round(time.monotonic() - started, 3)})

    def wait(self):
        """The store with its vectors, for the first call."""
        self.settle()
        if self.store is None:
            raise NoVectors
        return self.store

    def end(self):
        """The session has ended: what it was, with vectors or without, is said before the process ends."""
        if self.thread.is_alive():
            self.settle()


def said(log_path):
    """What a gate's log holds by now, whole lines only."""
    try:
        return [json.loads(line) for line in Path(log_path).read_bytes().split(b"\n")[:-1] if line.strip()]
    except OSError:
        return []


def without_vectors(entries):
    """1 when the gate said that the session had no vectors, 0 when it said that it had them and no recall ran without them.
    Silence is no proof: ``UNKNOWN``."""
    return 1 if any(entry.get("without_vectors") for entry in entries) else \
        0 if any(entry.get("vectors") is True for entry in entries) else UNKNOWN


def waited(entries):
    """How long a session waited for the model, by what its gate said, or has by now."""
    found = {}
    for entry in entries:
        found.update({key: entry[key] for key in ("waits_since", "waited") if key in entry})
    since = found.get("waits_since")
    return found["waited"] if "waited" in found else 0.0 if since is None else \
        min(LOAD_SECONDS, max(0.0, time.monotonic() - since))


def environment(folder):
    """What the tool process's emptied environment gets back for the model: no download, no reports, its folder."""
    from .stage0_local import OFFLINE

    return {**OFFLINE, "FASTEMBED_CACHE_PATH": folder}


def outlast():
    """The command line kills the process it started for its tools half a second after the session's end, before a load
    still going on can be told. So that process only stands for this one, which it starts: this one sees its input end and
    settles its load first. It stays in the session's process group, by which the route ends it and proves it gone."""
    from . import os_network

    if os_network.ENTERED in os.environ:  # started again under the system's block: it is that one already
        return
    child = os.fork()
    if child:
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_DFL)
        os._exit(int(os.waitpid(child, 0)[1] != 0))


def block_network():
    """The system's own block as well as Python's: the model is a native library. On macOS this starts the process again
    under it. Returns what must stay in the environment as its mark."""
    from . import os_network

    os_network.enter()
    return {os_network.ENTERED: os.environ[os_network.ENTERED]} if os_network.ENTERED in os.environ else {}
