"""Headless production stores, built once; mismatches retain old generations."""
import importlib.metadata
import json
import os
import math
import sqlite3
import struct
import uuid
from contextlib import contextmanager
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import delivery
from .common import commit, sha, write_json
from .delivery import question_clock

MODELS = {"off": ("", ""), "local": ("fastembed", "BAAI/bge-small-en-v1.5"),
          "voyage": ("voyage", "voyage-context-3")}
# Optional directory of earlier embedding caches, read only; misses use the run-owned cache.
CACHE_ROOT = Path(os.environ["FMP_CACHE_ROOT"]) if os.environ.get("FMP_CACHE_ROOT") else None


class RecallOptionError(ValueError):
    """Fixed harness diagnostics safe to show without logging corpus text."""


def parse_recall_options(raw):
    if not raw:
        return {}
    from hermes_lcm import config as module
    removed = {spec.name for spec in module.ENV_FIELD_SPECS if getattr(spec, "removed", "")}
    allowed = {f.name for f in fields(module.LCMConfig) if f.name.startswith("recall_")} - removed
    # --delivery-unit owns the delivery unit (session_mode would silently override an option).
    allowed.discard("recall_delivery_unit")
    options = {}
    for item in raw:
        key, sep, value = item.partition("=")
        if not sep or key not in allowed:
            raise RecallOptionError("--recall-option requires a known recall_ field and KEY=VALUE")
        if not value.strip():
            raise RecallOptionError("invalid --recall-option value for " + key)
        if key in options:
            raise RecallOptionError("repeated --recall-option " + key)
        options[key] = value
    # Use the selected product's parsers, including bounds, aliases and composite values.
    # Isolate both environment and YAML inputs; never mutate the process environment.
    env = {"LCM_" + key.upper(): value for key, value in options.items()}
    if not all(hasattr(module, name) for name in ("lcm_env", "_load_hermes_config_yaml_for_env")):
        raise RecallOptionError("--recall-option unsupported by the selected checkout")
    with patch.object(module, "lcm_env", return_value=env), \
            patch.object(module, "_load_hermes_config_yaml_for_env",
                         side_effect=lambda env=None, *, with_presence=False: ({}, False) if with_presence else {}):
        config = module.LCMConfig.from_env()
    if config.config_source_warnings:
        raise RecallOptionError("invalid --recall-option value")
    parsed = {key: getattr(config, key) for key in sorted(options)}
    if parsed.get("recall_guidance") == "look":
        raise RecallOptionError("--recall-option recall_guidance=look changes only the host's system prompt, not FMP's")
    # NaN or infinity cannot round-trip a manifest identity check (nan != nan).
    if any(isinstance(v, float) and not math.isfinite(v) for v in parsed.values()):
        raise RecallOptionError("invalid --recall-option value")
    return parsed


def safe(value):
    # Hash arbitrary dataset ids, avoiding path traversal and sanitization collisions.
    return sha(str(value).encode())[:24]


class ReadCache:
    """Read existing cache entries; misses use a run-owned production cache."""
    def __init__(self, provider, paths):
        self.provider, self.paths = provider, paths

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def embed_documents(self, texts):
        found = {}
        for path in self.paths:
            with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
                for text in texts:
                    row = con.execute("SELECT vector_dim, vector_f64_le FROM embedding_cache "
                                      "WHERE provider=? AND model=? AND content_sha256=?",
                                      (self.provider_id, self.model_id, sha(text.encode()))).fetchone()
                    if row:
                        found[text] = list(struct.unpack(f"<{row[0]}d", row[1]))
        missing = list(dict.fromkeys(t for t in texts if t not in found))
        if missing:
            found.update(zip(missing, self.provider.embed_documents(missing)))
        return [found[t] for t in texts]


class Stores:
    def __init__(self, root, config, repo, dataset_sha, lme, summaries="none", cache=None, store_text="speaker-prefix", recall_options=None):
        self.root, self.config, self.repo = Path(root), config, Path(repo)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset_sha, self.lme, self.summaries = dataset_sha, lme, summaries
        self.store_text = store_text
        self.recall_options = recall_options or {}
        self.base, sep, self.rerank = config.partition("+rerank:")
        if self.base not in MODELS or (sep and not self.rerank):
            raise ValueError("unsupported store configuration")
        self.provider_name, self.model = MODELS[self.base]
        self.provider = None
        if self.base != "off":
            if self.base == "local" and importlib.metadata.version("fastembed") != "0.8.0":
                raise ValueError("local requires fastembed==0.8.0")
            from benchmarking.longmemeval import ContentHashEmbeddingCache
            provider = lme.resolve_harness_provider(self.provider_name, self.model, use_embed_cache=False)
            local = ContentHashEmbeddingCache(provider, self.root / f"{self.base}-embed-cache.sqlite")
            paths = []
            for path in ([Path(cache)] if cache else sorted(CACHE_ROOT.glob("*cache*.sqlite")) if CACHE_ROOT else []):
                try:
                    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as con:
                        if con.execute("SELECT 1 FROM embedding_cache WHERE provider=? AND model=? LIMIT 1",
                                       (self.provider_name, self.model)).fetchone():
                            paths.append(path)
                except sqlite3.Error:
                    if cache:
                        raise
            self.provider = ReadCache(local, paths)
        self.identity = {"lcmx_commit": commit(repo), "config": self.base,
                         "dataset_sha256": dataset_sha, "summaries": summaries,
                         "provider": self.provider_name, "model": self.model,
                         "embedding_privacy": "raw-public-benchmark", "format": 4, "store_text": store_text}
        self.identity["effective_config"] = None  # Identity-only callers do not run a product tree.
        if lme is not None:
            lme._ensure_hermes_lcm_package()
            from hermes_lcm import config as config_module
            resolve_model = getattr(config_module, "effective_embedding_model", lambda provider, model: model)
            self.identity["effective_config"] = {"embeddings_enabled": self.base != "off",
                "embedding_provider": self.provider_name if self.base != "off" else "",
                "embedding_model": resolve_model(self.provider_name, self.model) if self.base != "off" else ""}
            if self.base == "voyage":
                self.identity["embedding_revision"] = self._embedding_revision(self._config(self.root))
        # D8: the path names every build input, so no build is reused across inputs.
        self.generation = "-".join([self.base, summaries, self.identity["lcmx_commit"][:12],
                                    sha(json.dumps(self.identity, sort_keys=True).encode())[:12]])

    def content(self, turn, date):
        name = turn.get("speaker")
        if not name or self.store_text == "plain":
            return turn["content"]
        if self.store_text == "name-date":
            name += " (" + datetime.fromisoformat(date).astimezone(timezone.utc).date().isoformat() + ")"
        return name + ": " + turn["content"]

    def directory(self, q):
        # Reranking is recall-time only; variants share the same ingestion.
        return self.root / self.generation / safe(q.store_id or q.qid)

    def expected(self, q):
        return {**self.identity, "id": q.store_id or q.qid, "session_map": q.session_map}

    def _config(self, directory):
        from hermes_lcm.config import LCMConfig
        return LCMConfig(database_path=str(directory / "lcm.db"), embeddings_enabled=self.base != "off",
                         embedding_provider=self.provider_name or "fastembed", embedding_model=self.model,
                         embedding_privacy_enabled=False, rerank_enabled=bool(self.rerank),
                         rerank_model=self.rerank or "rerank-2.5-lite")

    def _embedding_revision(self, config):
        from hermes_lcm import ingest_policy
        if ingest_policy.embedding_provider_requires_privacy(self.provider_name):
            return ingest_policy.embedding_privacy_revision(config)
        return None

    @contextmanager
    def engine(self, q, path=None, frozen=True):
        from hermes_lcm.store import MessageStore
        from hermes_lcm.dag import SummaryDAG
        from hermes_lcm.vector_store import VectorStore
        directory = path or self.directory(q)
        if path is None and json.loads((directory / "build-manifest.json").read_text()) != self.expected(q):
            raise RuntimeError("store manifest mismatch")
        config = self._config(directory)
        if frozen:
            for key, value in self.recall_options.items():
                setattr(config, key, value)
        store = MessageStore(config.database_path, ingest_protection_config=config)
        dag = SummaryDAG(config.database_path)
        vector = VectorStore(config.database_path, config=config)
        engine = SimpleNamespace(_config=config, _store=store, _dag=dag, _hermes_home=str(directory),
                                 current_session_id="__fmp_probe__" + safe(q.qid),
                                 _fmp_local_recall_guard=self.base == "local" and frozen,
                                 _fmp_voyage_recall_guard=self.base == "voyage" and frozen,
                                 _fmp_has_summaries=self.summaries == "deterministic")
        if self.provider:
            engine._lcm_embedding_provider_cache = ((self.provider_name, self.model), self.provider)
        if frozen:
            for obj in (store, dag, vector):
                obj._conn.execute("PRAGMA query_only=ON")
        try:
            yield engine, vector
        finally:
            vector.close()
            dag.close()
            store.close()

    def build(self, q):
        path = self.directory(q)
        expected = self.expected(q)
        manifest = path / "build-manifest.json"
        if manifest.exists() and (path / "lcm.db").exists() and json.loads(manifest.read_text()) == expected:
            return "reused"
        stage = path.with_name(path.name + ".building-" + uuid.uuid4().hex)
        stage.mkdir(parents=True)
        speakers = {}
        with self.engine(q, stage, frozen=False) as (engine, vectors):
            from hermes_lcm.chunking import iter_message_chunks
            from hermes_lcm.dag import SummaryNode
            from hermes_lcm.vector_store import EmbeddingIdentity
            if self.provider:
                revision = self._embedding_revision(engine._config) if self.base == "voyage" else None
                revision_options = {"revision": revision} if revision is not None else {}
                vectors.register_profile(self.model, self.provider_name, self.provider.dim, task="chunk",
                                         **revision_options)
                # Cloud recall validates the summary identity even when its corpus is empty.
                if revision is not None:
                    vectors.register_profile(self.model, self.provider_name, self.provider.dim, revision=revision)
                identity = EmbeddingIdentity.canonical(self.provider_name, self.model, revision or "", self.provider.dim,
                                                       "float32", "little", "chunk")
            for order, session in enumerate(q.sessions, 1):
                rows = [{"role": t["role"], "content": self.content(t, session["date"]),
                         "timestamp": session["date"]}
                        for t in session["turns"]]
                # Production ingest stamps timestamp/ingested_at from the store clock: run it at the
                # session date, so recency and event times behave as in a live store (LME and LoCoMo alike).
                with question_clock(session["date"]):
                    ids = engine._store.append_batch(session["session_id"], rows, source="benchmark",
                                                     conversation_id=session["session_id"])
                speakers.update({str(i): t["speaker"] for i, t in zip(ids, session["turns"]) if t.get("speaker")})
                if self.provider:
                    chunks = list(iter_message_chunks([{**r, "store_id": i} for i, r in zip(ids, rows)],
                                                       policy="conversational"))
                    for start in range(0, len(chunks), 64):
                        batch = chunks[start:start + 64]
                        embedded = self.provider.embed_documents([c.text for c in batch])
                        for c, v in zip(batch, embedded, strict=True):
                            vectors.record_chunk_embedding(c.chunk_id, self.model, v, store_id=c.store_id,
                                chunk_index=c.chunk_index, char_start=c.char_start, char_end=c.char_end,
                                token_estimate=c.token_estimate, identity=identity)
                if self.summaries == "deterministic":
                    text = self.lme.deterministic_session_summary(rows)
                    stamp = datetime.fromisoformat(session["date"]).timestamp() if session["date"] else None
                    node_id = engine._dag.add_node(SummaryNode(session_id=session["session_id"], depth=0, summary=text,
                        token_count=len(text.split()), source_token_count=sum(len(r["content"].split()) for r in rows),
                        source_type="messages", created_at=float(order), earliest_at=stamp, latest_at=stamp))
                    if self.provider:
                        if revision is None:
                            vectors.register_profile(self.model, self.provider_name, self.provider.dim)
                        summary_identity = vectors.capture_identity(self.model, provider=self.provider_name)
                        vectors.record_embedding(str(node_id), "summary", self.model,
                            self.provider.embed_documents([text])[0], identity=summary_identity)
        if self.base == "local":
            from hermes_lcm import command
            from benchmarking.longmemeval import certify_local_recall_store
            config = engine._config
            db_path = config.database_path
            registered = command._embedding_register_profiles(config, db_path, allow_download=False)
            if not isinstance(registered, dict):
                raise delivery.LocalRecallUnavailable("store_embedding_registration_failed")
            certify_local_recall_store(config, db_path, summaries=True)
        if self.base in ("local", "voyage"):
            with self.engine(q, stage, frozen=False) as (probe, _):
                with question_clock(q.question_date):
                    raw = delivery.dispatch("lcm_recall", {"query": q.question}, probe)
                if self.base == "voyage":
                    delivery.require_voyage_semantic(raw, summaries=probe._fmp_has_summaries)
                else:
                    delivery.require_local_semantic(raw)
        write_json(stage / "speakers.json", speakers)
        write_json(stage / "build-manifest.json", expected)
        if path.exists():
            path.rename(path.with_name(path.name + ".superseded-" + uuid.uuid4().hex))
        stage.rename(path)
        return "built"
