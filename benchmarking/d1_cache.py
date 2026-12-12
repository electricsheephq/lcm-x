"""D1 harness-only sealed cache; product chunking/retrieval remain untouched."""
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .longmemeval import ContentHashEmbeddingCache


def dispatch_digest(keys):
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def seal(path):
    """Publish the identity and ordered entry hashes after the sole writer exits."""
    path = Path(path)
    with closing(sqlite3.connect(path)) as db:
        identity = db.execute("SELECT identity FROM binding").fetchone()[0]
        rows = db.execute("SELECT key, checksum FROM entries ORDER BY key").fetchall()
    manifest = json.dumps({"identity": identity, "entries": rows}, separators=(",", ":"))
    path.with_suffix(".manifest.json").write_text(manifest)
    path.with_suffix(".manifest.json").chmod(0o444)
    path.chmod(0o444)
    return hashlib.sha256(manifest.encode()).hexdigest()


def merge(parts, target):
    parts = list(parts)
    identities = []
    for part in parts:
        with closing(sqlite3.connect(part)) as db:
            identities.append(db.execute("SELECT identity FROM binding").fetchone()[0])
    if len(set(identities)) != 1:
        raise ValueError("D1 cache part model/options mismatch")
    entries, duplicates = 0, 0
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("CREATE TABLE binding (identity TEXT NOT NULL)")
        db.execute("CREATE TABLE entries (key TEXT PRIMARY KEY, dim INTEGER, payload BLOB, checksum TEXT)")
        db.execute("INSERT INTO binding VALUES (?)", (identities[0],))
        for part in parts:
            with closing(sqlite3.connect(part)) as source:
                for key, dim, payload, checksum in source.execute("SELECT key, dim, payload, checksum FROM entries"):
                    existing = db.execute("SELECT dim, payload, checksum FROM entries WHERE key=?", (key,)).fetchone()
                    if existing is not None:
                        if existing != (dim, payload, checksum):
                            raise ValueError("D1 cache conflicting duplicate key")
                        duplicates += 1
                    else:
                        db.execute("INSERT INTO entries VALUES (?,?,?,?)", (key, dim, payload, checksum))
                        entries += 1
    return entries, duplicates


class D1Cache(ContentHashEmbeddingCache):
    """Workers walk identical batches from empty arm caches in the same order.
    Before call n, the serial cache holds exactly the keys from calls 0..n-1.
    """

    def __init__(self, provider, path, *, options, readonly=True, env=None):
        env = os.environ if env is None else env
        self.readonly = readonly
        self.partition = None
        self.plan = False
        self.verify_calls = None
        self._call_index = 0
        self._known = set()
        self.dispatch_log = env.get("LCM_D1_DISPATCH_LOG") if not readonly else None
        self.lookup_log = env.get("LCM_D1_LOOKUP_LOG") if not readonly else None
        partition = env.get("LCM_D1_BUILD_PARTITION") if not readonly else None
        verify = env.get("LCM_D1_VERIFY_CALLS") if not readonly else None
        if verify is not None:
            # Verify re-sends listed serial batches and compares them with a merged cache it never writes.
            calls = json.loads(verify)
            if partition is not None or not isinstance(calls, list) or not all(type(call) is int and call >= 0 for call in calls):
                raise ValueError("D1 verify calls must be a JSON list of call indices, without a build partition")
            self.verify_calls = set(calls)
            self.verify_against, self.verify_log = env.get("LCM_D1_VERIFY_AGAINST"), env.get("LCM_D1_VERIFY_LOG")
            if not self.verify_against or not self.verify_log:
                raise ValueError("D1 verify mode requires LCM_D1_VERIFY_AGAINST and LCM_D1_VERIFY_LOG")
        if partition == "plan":
            # Plan logs every serial call without sending anything or writing a row.
            self.plan = True
        elif partition is not None:
            values = partition.split("/")
            if len(values) != 2 or not all(value.isdecimal() for value in values):
                raise ValueError("D1 build partition must be i/P with 0 <= i < P")
            i, count = map(int, values)
            if not 0 <= i < count:
                raise ValueError("D1 build partition must be i/P with 0 <= i < P")
            self.partition = i, count
        self.options = options
        self.identity = json.dumps(
            [provider.provider_id, provider.model_id, options], sort_keys=True,
            separators=(",", ":"),
        )
        self.donor = json.loads(env["LCM_D1_DONOR"]) if not readonly and "LCM_D1_DONOR" in env else None
        if self.donor:
            report = json.loads(Path(env["LCM_D1_THREAD_REPORT"]).read_text())
            if [report["effective_intra_op_threads"]] != self.donor["effective_ort_threads"]:
                raise ValueError("D1 donor effective ORT threads differ")
            if self.verify_calls is None:
                self.donor_uri = (Path(self.donor["path"]) / "embeddings.sqlite").as_uri() + "?mode=ro"
                raw = Path(self.donor["plan"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != self.donor["plan_sha256"]:
                    raise ValueError("D1 donor plan log changed")
                self.donor_calls = {(row["keys_sha256"], row["sent"]) for row in map(json.loads, raw.splitlines())}
                raw = (Path(self.donor["path"]) / "embeddings.manifest.json").read_bytes()
                if hashlib.sha256(raw).hexdigest() != self.donor["manifest_sha256"]:
                    raise ValueError("D1 donor manifest changed")
                self.donor_expected = dict(json.loads(raw)["entries"])
        self.wall_ms = 0.0
        self.corruptions = 0
        self.manifest_hash = None
        self.expected = {}
        super().__init__(provider, path)
        if readonly:
            raw = Path(path).with_suffix(".manifest.json").read_bytes()
            manifest = json.loads(raw)
            if manifest["identity"] != self.identity:
                raise ValueError("D1 cache manifest model/options mismatch")
            self.expected = dict(manifest["entries"])
            self.manifest_hash = hashlib.sha256(raw).hexdigest()

    def _connect(self):
        return sqlite3.connect(self.cache_path.resolve().as_uri() + "?mode=ro", uri=True) if self.readonly else sqlite3.connect(self.cache_path)

    def _initialize(self):
        with closing(self._connect()) as db, db:
            if not self.readonly:
                db.execute("CREATE TABLE IF NOT EXISTS binding (identity TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, dim INTEGER, payload BLOB, checksum TEXT)")
                if not db.execute("SELECT 1 FROM binding").fetchone():
                    db.execute("INSERT INTO binding VALUES (?)", (self.identity,))
            if db.execute("SELECT identity FROM binding").fetchall() != [(self.identity,)]:
                raise ValueError("D1 cache model/options mismatch")

    def content_sha256(self, text):
        return hashlib.sha256((self.identity + "\0" + text).encode()).hexdigest()

    def _lookup(self, digests):
        found = {}
        with closing(self._connect()) as db:
            for key in dict.fromkeys(digests):
                row = db.execute("SELECT dim, payload, checksum FROM entries WHERE key=?", (key,)).fetchone()
                if row is None:
                    self.corruptions += int(self.readonly and key in self.expected)
                    continue
                dim, payload, checksum = row
                if not isinstance(payload, bytes):
                    self.corruptions += 1
                    continue
                actual = hashlib.sha256(key.encode() + payload).hexdigest()
                if actual != checksum or (self.readonly and self.expected.get(key) != checksum) or dim != self.dim:
                    self.corruptions += 1
                    continue
                try:
                    found[key] = self._decode_vector(dim, payload)
                except ValueError:
                    self.corruptions += 1
        return found

    def embed_documents(self, texts):
        start = time.perf_counter()
        try:
            keys = [self.content_sha256(text) for text in texts]
            found = self._lookup(keys)
            self.hits += sum(key in found for key in keys)
            self.misses += sum(key not in found for key in keys)
            call = self._call_index
            self._call_index += 1
            if self.lookup_log:
                unique = dict.fromkeys(keys)
                with Path(self.lookup_log).open("a") as log:
                    log.write(json.dumps({"call": call, "keys": len(unique), "hits": sum(key in found for key in unique)}, separators=(",", ":")) + "\n")
            if self.partition is not None:
                i, count = self.partition
                # prewarm_embedding_cache.flush_batch discards these placeholder vectors.
                found.update((key, [0.0] * self.dim) for key in keys
                             if key not in found and (call % count != i or key in self._known))
                self._known.update(keys)
            elif self.plan or self.verify_calls is not None:
                # Nothing is written, so a key sent by an earlier call counts as the serial cache's row.
                found.update((key, [0.0] * self.dim) for key in keys if key not in found and key in self._known)
                self._known.update(keys)
                if self.plan or call not in self.verify_calls:
                    fresh = dict.fromkeys(key for key in keys if key not in found)
                    if fresh and self.plan:
                        self._log_dispatch(call, fresh)
                    found.update((key, [0.0] * self.dim) for key in fresh)
            missing = dict((key, text) for key, text in zip(keys, texts) if key not in found)
            if missing and self.donor and self.verify_calls is None and self._load_call(call, missing, found):
                missing.clear()
            if missing:
                self.provider_dispatches += 1
                self._log_dispatch(call, missing)
                vectors = list(self._provider.embed_documents(list(missing.values())))
                if len(vectors) != len(missing):
                    raise ValueError("D1 provider vector count mismatch")
                rows = []
                with closing(self._connect()) as db, db:
                    for key, vector in zip(missing, vectors):
                        dim, payload = self._encode_vector(vector)
                        if dim != self.dim:
                            raise ValueError("D1 provider dimension mismatch")
                        found[key] = list(vector)
                        rows.append((key, dim, payload, hashlib.sha256(key.encode() + payload).hexdigest()))
                        if not self.readonly and self.verify_calls is None:
                            db.execute("INSERT OR REPLACE INTO entries VALUES (?,?,?,?)", rows[-1])
                if self.verify_calls is not None:
                    self._verify(call, rows)
            return [found[key] for key in keys]
        finally:
            self.wall_ms += (time.perf_counter() - start) * 1000

    def _load_call(self, call, missing, found):
        prefix = self.donor["identity"] + "\0"
        keys = [hashlib.sha256((prefix + text).encode()).hexdigest() for text in missing.values()]
        if (dispatch_digest(keys), len(keys)) not in self.donor_calls:
            return False
        with closing(sqlite3.connect(self.donor_uri, uri=True)) as source, closing(self._connect()) as target, target:
            for key, donor_key in zip(missing, keys):
                row = source.execute("SELECT dim, payload, checksum FROM entries WHERE key=?", (donor_key,)).fetchone()
                if row is None:
                    raise ValueError(f"D1 donor row missing for call {call}")
                dim, payload, checksum = row
                if (dim != self.dim or not isinstance(payload, bytes) or len(payload) != self.dim * 8
                        or hashlib.sha256(donor_key.encode() + payload).hexdigest() != checksum
                        or self.donor_expected.get(donor_key) != checksum):
                    raise ValueError(f"D1 donor row damaged for call {call}")
                target.execute("INSERT INTO entries VALUES (?,?,?,?)",
                               (key, dim, payload, hashlib.sha256(key.encode() + payload).hexdigest()))
                found[key] = self._decode_vector(dim, payload)
        self._log_dispatch(call, missing, loaded=True)
        return True

    def _log_dispatch(self, call, keys, *, loaded=False):
        if self.dispatch_log:
            row = {"call": call, "sent": 0 if loaded else len(keys), "keys_sha256": dispatch_digest(keys)}
            if loaded:
                row["loaded"] = len(keys)
            with Path(self.dispatch_log).open("a") as log:
                log.write(json.dumps(row, separators=(",", ":")) + "\n")

    def _verify(self, call, rows):
        with closing(sqlite3.connect(Path(self.verify_against).resolve().as_uri() + "?mode=ro", uri=True)) as db:
            mismatches = sum(db.execute("SELECT key, dim, payload, checksum FROM entries WHERE key=?", (row[0],)).fetchone() != row for row in rows)
        with Path(self.verify_log).open("a") as log:
            log.write(json.dumps({"call": call, "keys": len(rows), "mismatches": mismatches}, separators=(",", ":")) + "\n")

    def embed_query(self, text):
        start = time.perf_counter()
        try:
            return super().embed_query(text)
        finally:
            self.wall_ms += (time.perf_counter() - start) * 1000
