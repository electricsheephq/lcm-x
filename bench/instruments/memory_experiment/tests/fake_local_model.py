"""Importable, deterministic substitute for fastembed; no model or network."""

import hashlib
import multiprocessing
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from bench.instruments.memory_experiment import os_network

GUARD_ONLY = os.environ.get("STAGE0_FAKE_PYTHON_GUARD_ONLY") == "1"

# The real library loads ONNX Runtime at import, which reads its telemetry switch then and never again.
if __name__ == "fastembed":  # not where this file starts the command
    if os.environ.get("ORT_DISABLE_TELEMETRY") != "1":
        raise RuntimeError("the runtime's reports are on")
    if sys.platform == "darwin" and not GUARD_ONLY and not os_network.denied():
        raise RuntimeError("the system allows the network")
# The real library imports urllib3, which opens and binds a socket at import to look for IPv6.
if socket.has_ipv6:
    socket.socket(socket.AF_INET6)


class TextEmbedding:
    def __init__(self, *, model_name, cache_dir, threads, local_files_only):
        assert model_name == "BAAI/bge-small-en-v1.5" and threads == 1 and local_files_only
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        cache = Path(cache_dir)
        path = cache / "weights.onnx"
        if not path.exists():
            raise RuntimeError("private path " + str(cache))
        mode = cache / "mode"
        if multiprocessing.parent_process() and mode.exists() and mode.read_text() == "load":
            raise MemoryError("zqprivatelocalvector private message")
        self.cache = cache
        self.model = SimpleNamespace(model=SimpleNamespace(_model_path=str(path)), tokenizer=self)

    def encode_batch(self, texts):
        return [SimpleNamespace(overflowing=[1] if len(t.split()) > 512 else []) for t in texts]

    def query_embed(self, texts):
        return [self.vector(t) for t in texts]

    def embed(self, texts):
        mode = (self.cache / "mode").read_text() if (self.cache / "mode").exists() else ""
        (self.cache / f"pid-{os.getpid()}").touch()
        if mode == "crash":
            os._exit(5)
        if mode in ("once", "always", "private", "retry-slow", "per-batch", "kill-once", "retry-timeout"):
            # Only one slice carries each designated failing text.
            triggers = (0, 100, 400, 700) if mode == "per-batch" else (0,)
            for trigger in triggers:
                if any(f"zqprivatelocalvector {trigger} " in text for text in texts):
                    try:
                        (self.cache / f"fault-{trigger}").touch(exist_ok=False)
                    except FileExistsError:
                        if mode in ("retry-slow", "retry-timeout"):
                            (self.cache / f"retry-pid-{os.getpid()}").touch()
                            time.sleep(20)
                        if mode != "always":
                            continue
                    if mode == "private":
                        raise type("zqprivatelocalvector private class", (RuntimeError,), {})("zqprivatelocalvector private message")
                    if mode == "kill-once":
                        (self.cache / f"kill-pid-{os.getpid()}").touch()
                        time.sleep(20)
                    if mode == "retry-timeout":
                        time.sleep(1.1)
                    raise RuntimeError("zqprivatelocalvector private message")
        if mode == "socket":
            try:
                socket.socket()
            except Exception:
                pass  # the worker must still catch the attempted socket
        if mode in ("slow", "timeout"):
            time.sleep(20)
        if mode == "delay":
            time.sleep(0.15)
        if mode == "nan":
            return [[float("nan"), 1.0, 2.0] for _ in texts]
        if mode == "zero":
            return [[0.0, 0.0, 0.0] for _ in texts]
        return [self.vector(t) for t in texts]

    @staticmethod
    def vector(text):
        return [1.0 + b for b in hashlib.sha256(text.strip().encode()).digest()[:3]]


# In each worker: macOS refuses to lower a priority that is already the lowest.
if __name__ == "__mp_main__" and "--model-cache" in sys.argv:
    mode_file = Path(sys.argv[sys.argv.index("--model-cache") + 1]) / "mode"
    if mode_file.exists() and mode_file.read_text() == "nice-refused":
        def refused(increment):
            raise PermissionError(1, "zqprivatelocalvector private message")

        os.nice = refused

if __name__ == "__main__":
    from bench.instruments.memory_experiment.run import main
    from bench.instruments.memory_experiment import stage0_local
    import sqlite3
    from contextlib import closing

    cache = Path(sys.argv[sys.argv.index("--model-cache") + 1])
    mode = (cache / "mode").read_text() if (cache / "mode").exists() else ""
    if GUARD_ONLY:
        restart = stage0_local.WorkerPool.restart

        def tracked_restart(self, deadline):
            result = restart(self, deadline)
            for child in self.children:
                (cache / f"spawn-{child.pid}").touch()
            return result

        stage0_local.WorkerPool.restart = tracked_restart
    if mode in ("timeout", "retry-timeout"):
        embed = stage0_local.embed

        def short_timeout(db, config, *args):
            config.embedding_backfill_timeout_s = 3 if mode == "retry-timeout" else 2
            return embed(db, config, *args)

        stage0_local.embed = short_timeout
    if mode == "parent":
        encode_parallel = stage0_local.encode_parallel
        raised = False

        def failed_once(*args, **kwargs):
            global raised
            if not raised:
                raised = True
                raise OSError("zqprivatelocalvector private message")
            return encode_parallel(*args, **kwargs)

        stage0_local.encode_parallel = failed_once
    if (cache / "mutate").exists():
        embed = stage0_local.embed

        def changed(db, *args):
            provider = embed(db, *args)
            if (cache / "mutate").read_text() == "late":
                time.sleep(11)
                return provider
            with closing(sqlite3.connect(db)) as conn:
                sql = ("UPDATE messages SET content='changed' WHERE store_id=1" if (cache / "mutate").read_text() == "message"
                       else "DELETE FROM metadata WHERE key LIKE 'embedding_catchup:%'" if (cache / "mutate").read_text() == "receipt"
                       else "UPDATE lcm_chunk_vectors SET vec=zeroblob(length(vec))")
                conn.execute(sql)
                conn.commit()
            return provider

        stage0_local.embed = changed
    raise SystemExit(main(command=not GUARD_ONLY))
