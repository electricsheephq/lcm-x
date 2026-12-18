"""Read-only scorecard views of the classifier's own resolved history."""

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from fractions import Fraction
from importlib import import_module
from threading import local
from types import SimpleNamespace

from bench.instruments.gate_kit.live_rows import rt
from bench.instruments.quick_card import p2


def never_stored_system(engine, row):
    """Keep ordinary system prompts in the view, excluding generated system scaffolding."""
    return row.get("role") == "system" and engine._is_replayed_context_scaffold_message(row, bound=False)


def resolved_entries(classifier, plan, inserted, bindings, emissions):
    descriptors = {(e["view_seq"], e["output_index"]): e["emission_id"] for e in emissions}
    result = []
    for entry in plan.entries:
        ref = entry.ref
        if isinstance(ref, classifier.NewRow):
            ref = bindings.get(inserted.get(ref.index))
        elif entry.is_descriptor:
            ref = descriptors.get(ref)
        result.append(entry._replace(ref=ref, is_descriptor=entry.is_descriptor and ref is not None))
    return tuple(result)


def source_vector(messages):
    # Include the whole row so an in-place edit cannot inherit its old reference.
    return tuple((row, hashlib.sha256(json.dumps(row, sort_keys=True).encode()).digest()) for row in messages)


def source_positions(source, output):
    by_object, by_digest = defaultdict(list), defaultdict(list)
    output_counts = Counter(digest for _, digest in output)
    for i, (row, digest) in enumerate(source):
        by_object[id(row)].append((i, digest))
        by_digest[digest].append(i)
    for row, digest in output:
        if matches := by_object.get(id(row)):
            candidates = [i for i, original_digest in matches if original_digest == digest]
        else:
            candidates = by_digest[digest] if output_counts[digest] == 1 else ()
        yield candidates[0] if len(candidates) == 1 else None


def retained_entry(entry, source_entry):
    return entry if source_entry is None else entry._replace(ref=source_entry.ref, is_descriptor=source_entry.is_descriptor)


class Emission(dict):
    """Observe the classifier's actual fallback read, even if its run is later cut."""

    def __init__(self, emission, event):
        super().__init__(emission)
        self.event = event

    def __getitem__(self, name):
        value = super().__getitem__(name)
        if name == "next_occ_id" and value is None:
            self.event["next_occ_fallback_empty"] = 1
        return value


class Overlay:
    def __init__(self, fault=False, *, uid_mode=p2.UID_MODE, system_rows=False):
        self.fault = fault
        self.uid_mode = uid_mode
        self.system_rows = system_rows
        self.location = {"turn": 0, "phase": "build"}
        self.records, self.sources = defaultdict(list), {}
        self.turns, self.errors = [], []
        self.diverged = False
        self.classifier = self.ledger = None

    def hook(self, event, stage, action, *args):
        try:
            if self.fault:
                raise RuntimeError("injected P2 overlay hook failure")
            return action(*args)
        except Exception as exc:
            event["error"] += 1
            self.errors.append({key: event[key] for key in ("turn", "phase", "kind", "call")} |
                               {"hook": stage, "type": type(exc).__name__, "message": str(exc)[:120]})

    def event(self, kind, size=None):
        event = self.location | {"kind": kind, "call": len(self.turns) + 1} | dict.fromkeys(p2.BUCKETS, 0)
        if kind == "ingest":
            event.update(view_rows=size, head_rule=None, run_found=None, next_occ_fallback_empty=0,
                         divergence_affected=int(self.diverged))
        self.turns.append(event)
        return event

    @staticmethod
    def reader(engine):
        return closing(sqlite3.connect(rt.ro_uri(engine._config.database_path), uri=True))

    def snapshot(self, conn, engine):
        session = engine._session_id
        host_lineage, _ = engine._host_uid_lineage_key(session, require_complete=True)
        lineage = self.ledger.persisted_lineage(conn, session, self.ledger.lineage_key(host_lineage, session))
        return self.classifier.SqliteLedgerSnapshot(conn, lineage, session_id=session)

    @staticmethod
    def sequence(conn):
        return int(conn.execute("SELECT value FROM ledger_meta WHERE key='view_seq'").fetchone()[0])

    def remember(self, snap, kind, entries, sequence, *, emission=False):
        records = self.records[snap.lineage]
        if not emission:
            # Give read-only views an ordered slot between real ledger sequences.
            last = max(Fraction(sequence), max((r["view_seq"] for r in records), default=0))
            sequence = last + (int(last) + 1 - last) / 2
        records.append(dict(kind=kind, view_seq=sequence, entries=entries, real_emission=emission))
        same_kind = [r for r in records if r["kind"] == kind]
        if len(same_kind) > 2:
            records.remove(same_kind[0])

    def build_view(self, salt, messages, engine):
        predicate = {"never_stored": lambda row: never_stored_system(engine, row)} if self.system_rows else {}
        return self.classifier.build_view(salt, messages, uid_mode=self.uid_mode, **predicate)

    def classify(self, event, engine, messages):
        self.classifier = import_module("hermes_lcm.ingest_classifier")
        self.ledger = import_module("hermes_lcm.ingest_ledger")
        # EngineOracle requires this connection for its read helpers.
        oracle = self.classifier.EngineOracle(engine)
        snap = self.snapshot(oracle.store._conn, engine)
        eligible = {e["view_seq"] for e in snap.emissions if e["eligible"]}
        snap.records = tuple(
            r | {"eligible": not r["real_emission"] or r["view_seq"] in eligible,
                 "prefix_chain": self.ledger.prefix_chain(snap.salt, r["entries"])}
            for r in sorted(self.records[snap.lineage], key=lambda r: r["view_seq"], reverse=True)
        )
        snap.emissions = tuple(Emission(e, event) for e in snap.emissions)
        incoming = self.build_view(snap.salt, messages, engine)
        result = self.classifier.classify(incoming, snap, oracle, uid_mode=self.uid_mode)
        event.update(head_rule=result.head.kind, run_found=result.run is not None)
        return result, source_vector(messages)

    def compare(self, event, rows, inserted, unmatched):
        disagreements = []
        for i, row in enumerate(rows):
            stored = i in inserted
            is_new = row.verdict == "new"
            if stored != is_new:
                disagreements.append({"index": i, "p2": row.verdict, "engine": "stored" if stored else "known"})
            if not event["divergence_affected"]:
                if row.reason == "deferred":
                    bucket = "deferred"
                elif is_new:
                    bucket = "both_new" if stored else "p2_new_engine_known"
                else:
                    bucket = "p2_known_engine_stored" if stored else "both_known"
                event[bucket] += 1
        if unmatched and not event["divergence_affected"]:
            event["unmatched_stored"] = unmatched
        if disagreements or unmatched:
            event["disagreements"] = disagreements
            event["unmapped_engine_inserts"] = unmatched
            self.diverged = True

    def finish_ingest(self, event, engine, observed, inserted, before):
        if observed is None or inserted is None:
            return
        result, source = observed
        with self.reader(engine) as conn:
            conn.execute("BEGIN")
            snap = self.snapshot(conn, engine)
            added = {row[0] for row in conn.execute(
                "SELECT store_id FROM messages WHERE store_id > ? AND conversation_id = ? AND session_id = ?",
                (before, engine._conversation_id, engine._session_id),
            )}
            inserted = {i: store_id for i, store_id in inserted.items() if store_id in added}
            occs = defaultdict(list)
            for occ, binding in snap.bindings.items():
                if binding["store_id"] in added:
                    occs[binding["store_id"]].append(occ)
            bindings = {sid: ids[0] for sid, ids in occs.items() if len(ids) == 1}
            entries = resolved_entries(self.classifier, result.writes, inserted, bindings, snap.emissions)
            if result.lineage != snap.lineage:
                # The engine adopted the provisional lineage during this ingest.
                records = sorted(self.records[snap.lineage] + self.records.pop(result.lineage, []),
                                 key=lambda record: record["view_seq"])
                self.records[snap.lineage] = []
                for kind in ("ingest", "emission"):
                    self.records[snap.lineage].extend([r for r in records if r["kind"] == kind][-2:])
                self.sources.pop(result.lineage, None)
            self.remember(snap, "ingest", entries, self.sequence(conn))
        self.sources[snap.lineage] = source, entries
        self.compare(event, result.rows, inserted, len(added - set(inserted.values())))
        return True

    def skip_view(self, event, reason):
        event.update(skipped_views=1, skip_reason=reason)
        self.diverged = True

    def before_ingest(self, event, engine, messages):
        with self.reader(engine) as conn:
            before = conn.execute("SELECT COALESCE(max(store_id), 0) FROM messages").fetchone()[0]
        return self.classify(event, engine, messages), before

    def before_compress(self, engine, messages):
        with self.reader(engine) as conn:
            return self.sequence(conn), source_vector(messages)

    def finish_compress(self, event, engine, before, returned):
        sequence, original = before
        with self.reader(engine) as conn:
            conn.execute("BEGIN")
            snap = self.snapshot(conn, engine)
            fresh = [e for e in snap.emissions if e["view_seq"] > sequence]
            if not fresh:
                return True  # A sanitize-only pass leaves no emission vector to record.
            handle = engine._emission_handle
            if not isinstance(returned, list) or not handle or handle.lineage != snap.lineage:
                return False
            rows = {e["output_index"]: e for e in fresh if e["view_seq"] == handle.view_seq}
            if not rows or any(not 0 <= i < len(returned) for i in rows):
                return False
            source, entries = self.sources.get(snap.lineage, ((), ()))
            # The compressor may have ingested the exact input again inside the call.
            if [key for _, key in source] == [key for _, key in original]:
                original_entries = entries
            else:
                original_entries = tuple(entries[i] if i is not None else None
                                         for i in source_positions(source, original))
            incoming = self.build_view(snap.salt, returned, engine)
            vector = []
            for row, i in zip(incoming, source_positions(original, source_vector(returned)), strict=True):
                entry = self.ledger.ViewEntry(row.identity_digest, row.stamp_digest, row.uidset_digest, None)
                generated = rows.get(row.index)
                if generated:
                    if generated["descriptor_digest"] != row.identity_digest:
                        return False
                    entry = entry._replace(ref=generated["emission_id"], is_descriptor=True)
                else:
                    entry = retained_entry(entry, original_entries[i] if i is not None else None)
                    event["unresolved_retained"] += entry.ref is None
                vector.append(entry)
            self.remember(snap, "emission", tuple(vector), handle.view_seq, emission=True)
        return True

    @contextmanager
    def installed(self):
        factory = rt.engine

        def create(engine_module, *args, **kwargs):
            def construct(*engine_args, **engine_kwargs):
                engine = engine_module.LCMEngine(*engine_args, **engine_kwargs)
                self.attach(engine)
                return engine

            # Keep the kit's session-start policy, but attach before it runs.
            return factory(SimpleNamespace(LCMEngine=construct), *args, **kwargs)

        rt.engine = create
        try:
            yield
        finally:
            rt.engine = factory

    def attach(self, engine):
        ingest, transaction, compress = engine._ingest_messages, engine._ingest_messages_transaction, engine.compress
        calls = local()

        def observed_ingest(messages, **kwargs):
            previous = getattr(calls, "active", None)
            if kwargs.get("no_view"):
                calls.active = None
                try:
                    return ingest(messages, **kwargs)
                finally:
                    calls.active = previous
            event = self.event("ingest", len(messages))
            observed, before = self.hook(event, "ingest_before", self.before_ingest, event, engine, messages) or (None, None)
            inserted = []
            calls.active = event, inserted
            try:
                result = ingest(messages, **kwargs)
            except BaseException:
                self.skip_view(event, "ingest_raised")
                raise
            finally:
                calls.active = previous
            finished = self.hook(event, "ingest_after", self.finish_ingest, event, engine, observed,
                                 inserted[-1] if inserted else None, before)
            if not finished:
                self.skip_view(event, "hook_error" if event["error"] else "early_return")
            return result

        def observed_transaction(messages, after_commit, *args, **kwargs):
            result = transaction(messages, after_commit, *args, **kwargs)
            if (active := getattr(calls, "active", None)) and (prepared := kwargs.get("prepared")) is not None:
                event, inserted = active
                # The engine discards this callback on rollback, including internal retries.
                after_commit.append(lambda: self.hook(
                    event, "ingest_commit", lambda: inserted.append(dict(prepared.get("stored_at", {}))),
                ))
            return result

        def observed_compress(messages, *args, **kwargs):
            event = self.event("emission")
            event["unresolved_retained"] = 0
            before = self.hook(event, "compress_before", self.before_compress, engine, messages)
            if before is None:
                self.skip_view(event, "compress_hook_error")
                return compress(messages, *args, **kwargs)
            try:
                result = compress(messages, *args, **kwargs)
            except BaseException:
                self.skip_view(event, "compress_raised")
                raise
            finished = self.hook(event, "compress_after", self.finish_compress, event, engine, before, result)
            if not finished:
                self.skip_view(event, "compress_hook_error" if event["error"] else "compress_vector_missing")
            return result

        engine._ingest_messages = observed_ingest
        engine._ingest_messages_transaction = observed_transaction
        engine.compress = observed_compress

    def state(self):
        ledger = import_module("hermes_lcm.ingest_ledger")
        return {
            "turns": self.turns, "errors": self.errors, "diverged": self.diverged,
            "records": {lineage: [
                r | {"view_seq": str(r["view_seq"]), "entries": ledger.encode_entries(r["entries"]).hex()}
                for r in records
            ] for lineage, records in self.records.items()},
        }

    def extend(self, state):
        ledger = import_module("hermes_lcm.ingest_ledger")
        self.turns.extend(state["turns"])
        self.errors.extend(state["errors"])
        self.diverged = state["diverged"]
        for lineage, records in state["records"].items():
            self.records[lineage] = [
                r | {"view_seq": Fraction(r["view_seq"]), "entries": tuple(ledger.decode_entries(bytes.fromhex(r["entries"])))}
                for r in records
            ]

    def result(self, neutrality):
        views = [t for t in self.turns if t["kind"] == "ingest"]
        heads = Counter(t["head_rule"] or "unclassified" for t in views)
        totals = {key: sum(t.get(key, 0) for t in self.turns) for key in (
            *p2.BUCKETS, "unresolved_retained", "next_occ_fallback_empty", "skipped_views", "divergence_affected",
        )}
        return {key: value for key, value in neutrality.items() if key in ("neutral", "first_difference", "baseline_error")} | {
            "uid_mode": self.uid_mode, "turns": self.turns, "totals": totals, "errors": self.errors,
            "views": len(views), "runs_found": sum(t["run_found"] is True for t in views),
            "head_rules": {rule: heads[rule] for rule in ("h1", "h2", "h3", "h4", "unclassified")},
        }
