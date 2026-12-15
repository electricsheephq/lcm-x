"""Declared cell operations and isolated synthetic engine driver for #1340."""

from contextlib import closing, contextmanager
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

STAMP = "profile:owner"
ROWS = dict(zip(("own-path", "shared", "unverified", "new", "unstamped", "stamp-match", "foreign"),
                (f"D{number}" for number in range(1, 8))))
SNAPSHOT = """
import hashlib, json, sqlite3, sys
from contextlib import closing
from pathlib import Path
path = Path(sys.argv[1])
messages, leaves, summaries, identities, stamp = [], [], [], [], None
if path.is_file():
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        tables = {row[0] for row in db.execute('SELECT name FROM sqlite_master WHERE type = ?', ('table',))}
        if 'messages' in tables:
            messages = db.execute('SELECT * FROM messages ORDER BY store_id').fetchall()
            identities = db.execute('SELECT session_id, role, content FROM messages ORDER BY store_id').fetchall()
        if 'summary_nodes' in tables:
            summaries = db.execute('SELECT * FROM summary_nodes ORDER BY node_id').fetchall()
            leaves = db.execute('SELECT node_id FROM summary_nodes WHERE depth=0 ORDER BY node_id').fetchall()
        if 'metadata' in tables:
            row = db.execute('SELECT value FROM metadata WHERE key=?', ('profile:owner',)).fetchone()
            stamp = row[0] if row else None
def digest(rows):
    content = json.dumps([rows, summaries], sort_keys=True, default=repr).encode()
    return hashlib.sha256(content).hexdigest()
no_tail = [row for row in messages if row[1] != 'previous-owner']
print(json.dumps(dict(rows=len(messages), leaves=len(leaves), stamp=stamp, digest=digest(messages),
                      identities=[hashlib.sha256(json.dumps(row).encode()).hexdigest() for row in identities],
                      digest_without_tail=digest(no_tail), tail_rows=len(messages)-len(no_tail))))
"""


def snapshot(path):
    result = subprocess.run([sys.executable, "-I", "-c", SNAPSHOT, str(path)],
                            text=True, capture_output=True, timeout=15, check=True)
    return json.loads(result.stdout)


def history(prefix, start=0, stop=16):
    return [{"role": "user" if i % 2 == 0 else "assistant",
             "content": f"{prefix} message {i}: " + "The synthetic record has enough text to summarize. " * 24}
            for i in range(start, stop)]


def seed(path, stamp=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT)")
        if stamp is not None:
            db.execute("INSERT INTO metadata VALUES(?, ?)", (STAMP, stamp))
    return path


@contextmanager
def held_writer(path, write_connection=None):
    with closing(sqlite3.connect(path, isolation_level=None, timeout=5)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        if write_connection is not None:
            timeout = write_connection.execute("PRAGMA busy_timeout").fetchone()[0]
            write_connection.execute("PRAGMA busy_timeout = 0")
        try:
            yield
        finally:
            if write_connection is not None:
                write_connection.execute(f"PRAGMA busy_timeout = {timeout}")
            writer.execute("ROLLBACK")


class World:
    def __init__(self, tree, root, worker, base_tree):
        self.root, self.worker, self.base_tree = root, worker, base_tree
        self.active_profile = "default"
        self.naming = True
        self.operations = []
        self.candidate = (tree / "store_owner.py").is_file()

        def no_network(event, _args):
            if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
                raise RuntimeError("network is disabled in the store guard grid")

        sys.addaudithook(no_network)
        agent = ModuleType("agent")
        agent.__path__ = [str(tree / "bench/instruments/gate_kit/live_rows/host")]
        sys.modules["agent"] = agent
        host = ModuleType("hermes_cli")
        host.__path__ = []
        sys.modules["hermes_cli"] = host
        constants = ModuleType("hermes_constants")
        constants.profile_name_for_home = lambda home: Path(home).name if self.naming else None
        sys.modules["hermes_constants"] = constants
        profiles = ModuleType("hermes_cli.profiles")
        profiles.current_profile_name = lambda *, default: (self.active_profile or default) if self.naming else None
        sys.modules["hermes_cli.profiles"] = profiles
        spec = importlib.util.spec_from_file_location(
            "hermes_lcm", tree / "__init__.py", submodule_search_locations=[str(tree)],
        )
        sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
        from hermes_lcm import db_bootstrap, escalation, store, tokens
        from hermes_lcm.config import LCMConfig
        from hermes_lcm.engine import LCMEngine

        tokens._encoder_ready = True  # offline counter, no tiktoken asset lookup
        escalation._call_llm_for_summary = lambda *a, **k: "Earlier synthetic records. Expand for details about: records."
        db_bootstrap._integrity_check_interval_hours = lambda: -1.0  # no background SQLite connections
        self.config, self.engine, self.store, self.bootstrap = LCMConfig, LCMEngine, store, db_bootstrap
        if self.candidate:
            from hermes_lcm import store_owner

            self.owner = store_owner
            self.refused = store_owner.StoreOwnerRefused
        else:
            self.refused = ()

    def make(self, home, path=None, shared=False):
        extra = {"allow_shared_database": shared} if self.candidate else {}
        config = self.config(database_path=str(path) if path else "", embeddings_enabled=False,
                             summary_model="synthetic", fresh_tail_count=2, leaf_chunk_tokens=400,
                             deferred_maintenance_enabled=False, **extra)
        return self.engine(config=config, hermes_home=str(home) if home else "")

    def attempt(self, engine, name, *, home=None, compact=True, warm=False, view=None):
        stamp, refusal, opened = "none", "", False
        retryable = False
        prior = engine.__dict__.get("_store")
        with (patch.object(self.store, "put_store_on_host_list", wraps=self.store.put_store_on_host_list) as register,
              patch.object(self.store, "hold_store_locks", wraps=self.store.hold_store_locks) as hold,
              patch.object(sqlite3, "connect", wraps=sqlite3.connect) as connect):
            try:
                kwargs = {"hermes_home": str(home)} if home else {}
                engine.on_session_start(name, platform="cli", context_length=8000, **kwargs)
                opened = True
                view = history(name) if view is None else view
                engine.ingest(view)
                if compact:
                    engine.compress(view, current_tokens=7000, force=True, bypass_cooldown=True)
            except self.refused as exc:
                refusal = str(exc)
                retryable = isinstance(exc, self.owner.StoreOwnerUnverified)
            if self.candidate:
                decision = engine._storage_owner
                stamp = decision.stamp_status
                row = ROWS[decision.decision]
            else:
                row = "unguarded"
            bound = engine.__dict__.get("_store")
            return dict(row=row, stamp_outcome=stamp, opened=opened, refusal=refusal, retryable=retryable,
                        warm=warm, compacts=compact,
                        host_entries=register.call_count, lock_calls=hold.call_count,
                        probe_connects=sum(str(call.args[0]).endswith("?mode=ro") for call in connect.call_args_list),
                        bound_locks=bool(bound and bound._file_locks),
                        prior_open=bool(prior and prior.connection),
                        pending_tails=len(engine._pending_session_tails))

    def record(self, name, row, expected_stamp, before, after, data, *, outcome="none", **evidence):
        self.operations.append(dict(
            name=name, expect=row, expect_stamp=expected_stamp, expect_stamp_outcome=outcome,
            stamp_before=before["stamp"], stamp_after=after["stamp"], rows_stored=after["rows"] - before["rows"],
            leaves_published=after["leaves"] - before["leaves"], digest_before=before["digest"], digest_after=after["digest"],
            **data, **evidence,
        ))

    def operation(self, name, row, stamp, *, home=None, path=None, explicit=False, shared=False, outcome="none"):
        db = path or (home or self.root / ".hermes") / "lcm.db"
        before = snapshot(db)
        engine = self.make(home, db if explicit else None, shared)
        try:
            data = self.attempt(engine, name)
        finally:
            engine.shutdown()
        self.record(name, row, stamp, before, snapshot(db), data, outcome=outcome)

    def run(self, cell):
        getattr(self, cell.lower())()
        return {"operations": self.operations}

    def g1(self):
        self.operation("owner", "D1", "owner", home=self.root / "owner", outcome="written")

    def g2(self):
        for number, order in enumerate((("owner", "work"), ("work", "owner"))):
            for profile in order:
                self.operation(f"{number}-{profile}", "D1", profile,
                               home=self.root / str(number) / profile, outcome="written")

    def g3(self):
        home = self.root / "owner"
        self.operation("explicit-own-default", "D1", "owner", home=home, explicit=True, outcome="written")
        # Seed the same opening condition on main, which does not write profile stamps.
        self.ensure_fixture_stamp(home / "lcm.db", "owner")
        self.operation("inheriting-profile", "D7", "owner", home=self.root / "work", path=home / "lcm.db", explicit=True)

    def g4(self):
        for owner, visitor in (("owner", "work"), ("work", "owner")):
            path = seed(self.root / f"{owner}.db", owner)
            for shared in (False, True):
                self.operation(f"{owner}-{visitor}-{shared}", "D2" if shared else "D7", owner,
                               home=self.root / visitor, path=path, explicit=True, shared=shared)

    def g5(self):
        owner, visitor = self.root / "owner", self.root / "work"
        path = seed(owner / "lcm.db")
        self.operation("legacy-visitor", "D5", None, home=visitor, path=path, explicit=True)
        self.operation("legacy-owner", "D1", "owner", home=owner, outcome="written")
        self.ensure_fixture_stamp(path, "owner")
        self.operation("legacy-visitor-after-stamp", "D7", "owner", home=visitor, path=path, explicit=True)

    def g6(self):
        db = seed(self.root / ".hermes" / "lcm.db", "default")
        for name, profile, shared, row in (
            ("visitor", "work", False, "D7"), ("shared", "work", True, "D2"),
            ("owner", "default", False, "D6"), ("unknown", None, False, "D7"),
        ):
            self.active_profile = profile
            self.operation(name, row, "default", path=db, shared=shared)
        before = snapshot(db)
        engine = self.make(None)
        self.active_profile = "default"
        try:
            engine.on_session_start("first-owner", platform="cli")
            self.active_profile = "work"
            data = self.attempt(engine, "owner-to-visitor", warm=True)
        finally:
            engine.shutdown()
        self.record("owner-to-visitor", "D7", "default", before, snapshot(db), data)
        before = snapshot(db)
        engine = self.make(None)
        try:
            data = self.attempt(engine, "lazy-visitor")
            if not self.candidate:
                engine.shutdown()
                engine = self.make(None)
            refused_snapshot = snapshot(db)
            # The candidate is still lazy (refused); the main engine remains open.
            self.active_profile = "default"
            back = self.attempt(engine, "visitor-to-owner")
        finally:
            engine.shutdown()
        after = snapshot(db)
        self.record("lazy-visitor", "D7", "default", before, refused_snapshot, data)
        self.record("visitor-to-owner", "D6", "default", refused_snapshot, after, back)
        engine = self.make(None, shared=True)
        self.active_profile = "work"
        try:
            engine.on_session_start("first-shared-visitor", platform="cli")
            if self.candidate:
                engine._config.allow_shared_database = False
            self.active_profile = "default"
            back = self.attempt(engine, "warm-visitor-to-owner", warm=True)
        finally:
            engine.shutdown()
        self.record("warm-visitor-to-owner", "D6", "default", after, snapshot(db), back)

    def g7(self):
        first = self.root / "old" / "owner"
        seed(first / "lcm.db", "owner")
        moved = self.root / "moved" / "owner"
        moved.parent.mkdir()
        first.rename(moved)
        self.operation("same-name-move", "D1", "owner", home=moved)
        other = self.root / "work"
        moved.rename(other)
        self.operation("move-into-work-home", "D1", "work", home=other, outcome="written")

    def g8(self):
        for stamp, row in (("work", "D7"), ("owner", "D6")):
            home = self.root / stamp / "owner"
            target = seed(self.root / f"{stamp}.db", stamp)
            home.mkdir(parents=True)
            (home / "lcm.db").symlink_to(target)
            self.operation(f"symlink-{stamp}", row, stamp, home=home, path=target)

    def g9(self):
        for pending in (False, True):
            home, foreign = self.root / "owner", self.root / "work"
            db = seed(self.root / f"rebind-{pending}.db", "owner")
            before = snapshot(db)
            engine = self.make(home, db)
            try:
                engine.on_session_start("previous-owner", platform="cli")
                original = engine._store
                if pending:
                    tail = history("pending-owner", stop=1)
                    engine._pending_session_tails.append(dict(
                        store=original, kind="warm", session_id="previous-owner", conversation_id="previous-owner",
                        after_store_id=0, messages=tail, metadata_messages=tail, estimates=[300], source="cli",
                    ))
                    append = engine._append_ingest_batch

                    def busy_tail(batch):
                        if batch["session_id"] == "previous-owner":
                            raise sqlite3.OperationalError("database is locked")
                        return append(batch)

                    with patch.object(engine, "_append_ingest_batch", busy_tail):
                        data = self.attempt(engine, f"visitor-{pending}", home=foreign, warm=True)
                    engine._retry_session_end_tails()
                    drained = not engine._pending_session_tails and original.connection is None
                else:
                    data = self.attempt(engine, f"visitor-{pending}", home=foreign, warm=True)
                    drained = True
                if not self.candidate:
                    engine.shutdown()
                    engine = self.make(home, db)
                after = snapshot(db)
                self.record(f"visitor-{pending}", "D7", "owner", before, after, data,
                            expect_pending=pending, drained=drained, protected_tail_rows=after["tail_rows"],
                            digest_without_tail=after["digest_without_tail"])
                back = self.attempt(engine, f"back-{pending}", home=home)
            finally:
                engine.shutdown()
            self.record(f"back-{pending}", "D6", "owner", after, snapshot(db), back)

    def g10(self):
        db = self.root / "explicit.db"
        self.operation("creator", "D4", "owner", home=self.root / "owner", path=db, explicit=True, outcome="written")
        self.ensure_fixture_stamp(db, "owner")
        self.operation("creator-visitor", "D7", "owner", home=self.root / "work", path=db, explicit=True)

    def g11(self):
        self.naming = False
        self.operation("own-unnamed", "D1", None, home=self.root / "owner")
        for name, stamp, shared, row in (("legacy", None, False, "D5"), ("shared", "owner", True, "D2"),
                                         ("stamped", "owner", False, "D7")):
            db = seed(self.root / f"{name}.db", stamp)
            self.operation(name, row, stamp, home=self.root / "work", path=db, explicit=True, shared=shared)

    def g12(self):
        db = self.root / "roundtrip.db"
        home = self.root / "owner"
        self.operation("roundtrip", "D4", "owner", home=home, path=db, explicit=True, outcome="written")
        if not self.candidate:
            self.ensure_fixture_stamp(db, "owner")
        replay = self.worker(self.base_tree, self.root / "base-replay", "--replay", db)
        self.operations[-1]["roundtrip"] = replay
        engine = self.make(home, db)
        try:
            data = self.attempt(engine, "roundtrip", view=history("roundtrip", stop=48))
        finally:
            engine.shutdown()
        before, after = replay["after"], snapshot(db)
        self.record("after-roundtrip", "D6", "owner", before, after, data,
                    expect_new_rows=16, continued_history=no_copies(before, after))

    def replay(self, db):
        before = snapshot(db)
        engine = self.make(self.root / "owner", db)
        try:
            engine.on_session_start("roundtrip", platform="cli", context_length=8000)
            engine.ingest(history("roundtrip"))
        finally:
            engine.shutdown()
        replayed = snapshot(db)
        engine = self.make(self.root / "owner", db)
        try:
            engine.on_session_start("roundtrip", platform="cli", context_length=8000)
            extended = history("roundtrip", stop=32)
            engine.ingest(extended)
            engine.compress(extended, current_tokens=7000, force=True, bypass_cooldown=True)
        finally:
            engine.shutdown()
        return {"before": before, "replayed": replayed, "after": snapshot(db)}

    def g13(self):
        home = self.root / "owner"
        db = seed(home / "lcm.db")
        if self.candidate:
            write_stamp = self.owner._write_stamp

            def collide(connection, profile):
                with held_writer(db, connection):
                    write_stamp(connection, profile)

            with patch.object(self.owner, "_write_stamp", collide):
                self.operation("stamp-busy", "D1", None, home=home, outcome="pending")
        else:
            self.operation("stamp-busy", "D1", None, home=home, outcome="pending")
        self.operation("stamp-after-busy", "D1", "owner", home=home, outcome="written")

    def g14(self):
        path = seed(self.root / "stat-error.db", "owner")
        if self.candidate:
            stat = os.stat

            def inaccessible(name, *args, **kwargs):
                if name == str(path):
                    raise PermissionError("synthetic stat failure")
                return stat(name, *args, **kwargs)

            with patch.object(self.owner.os, "stat", inaccessible):
                self.operation("stat-error", "D3", "owner", home=self.root / "work", path=path, explicit=True)
        else:
            self.operation("stat-error", "D3", "owner", home=self.root / "work", path=path, explicit=True)

    @contextmanager
    def busy_stamp_probe(self, path):
        if not self.candidate:
            yield
            return
        connect, read_stamp = sqlite3.connect, self.owner.read_stamp
        probe_uri = path.as_uri() + "?mode=ro"
        probe = None
        fired = False

        def capture_probe(database, *args, **kwargs):
            nonlocal probe
            connection = connect(database, *args, **kwargs)
            if database == probe_uri:
                probe = connection
            return connection

        def read(connection):
            nonlocal fired
            if connection is probe and not fired:
                fired = True
                raise sqlite3.OperationalError("database is locked")
            return read_stamp(connection)

        with patch.object(sqlite3, "connect", capture_probe), patch.object(self.owner, "read_stamp", read):
            yield

    def g15(self):
        home = self.root / "owner"
        db = seed(self.root / "explicit.db", "owner")
        before = snapshot(db)
        engine = self.make(home, db)
        try:
            with self.busy_stamp_probe(db):
                busy = self.attempt(engine, "explicit-stamp-busy", compact=False, view=[])
            after_busy = snapshot(db)
            self.record("explicit-stamp-busy", "D3", "owner", before, after_busy, busy,
                        expect_probes=1, expect_retryable=True)
            retry = self.attempt(engine, "explicit-stamp-retry")
        finally:
            engine.shutdown()
        self.record("explicit-stamp-retry", "D6", "owner", after_busy, snapshot(db), retry)

        own_db = seed(home / "lcm.db", "owner")
        with self.busy_stamp_probe(own_db):
            self.operation("own-path-stamp-busy-armed", "D1", "owner", home=home, path=own_db, explicit=True)

    def ensure_fixture_stamp(self, db, owner):
        if not self.candidate:
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("INSERT INTO metadata VALUES(?, ?)", (STAMP, owner))


def no_copies(before, after):
    rows = after["identities"]
    return rows[:before["rows"]] == before["identities"] and len(rows) == len(set(rows))
