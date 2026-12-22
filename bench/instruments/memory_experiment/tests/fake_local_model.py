"""Importable, deterministic substitute for fastembed; no model or network."""

import hashlib
import os
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from bench.instruments.memory_experiment import os_network

# The real library loads ONNX Runtime at import, which reads its telemetry switch then and never again.
if __name__ == "fastembed":  # not where this file starts the command
    if os.environ.get("ORT_DISABLE_TELEMETRY") != "1":
        raise RuntimeError("the runtime's reports are on")
    if sys.platform == "darwin" and not os_network.denied():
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
        if mode == "socket":
            try:
                socket.socket()
            except Exception:
                pass  # the worker must still catch the attempted socket
        if mode == "slow":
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


# The workspace sandbox denies nice(2); exercise the call in the spawned
# process while leaving the production command fail-closed if it is denied.
if __name__ in ("__main__", "__mp_main__"):
    def nice(increment):
        assert increment == 10
        return 10

    os.nice = nice

if __name__ == "__main__":
    from bench.instruments.memory_experiment.run import main
    from bench.instruments.memory_experiment import stage0_local
    import sqlite3
    from contextlib import closing

    cache = Path(sys.argv[sys.argv.index("--model-cache") + 1])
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
    raise SystemExit(main(command=True))
