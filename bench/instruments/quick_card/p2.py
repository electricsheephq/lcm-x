"""Observe the ranked classifier without applying its write plan."""

import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from itertools import zip_longest

from bench.instruments.gate_kit.live_rows.run import digest

UID_MODE = "shadow"
BUCKETS = (
    "both_new", "both_known", "p2_known_engine_stored", "p2_new_engine_known", "deferred", "error",
)


def occurrence_key(row_digest, calls):
    if isinstance(calls, str):
        calls = json.loads(calls)
    # Empty assistant tool-call carriers share a content digest. Their call IDs distinguish them.
    return row_digest, tuple(call.get("id") for call in calls or ())


def count_rows(verdicts, host_keys, added):
    counts, reasons = dict.fromkeys(BUCKETS, 0), Counter()
    available = Counter(added)
    for verdict, key in zip(verdicts, host_keys, strict=True):
        stored = available[key] > 0
        available[key] -= stored
        reasons[verdict.reason or "unspecified"] += 1
        if verdict.reason == "deferred":
            bucket = "deferred"
        elif verdict.verdict == "new":
            bucket = "both_new" if stored else "p2_new_engine_known"
        else:
            bucket = "p2_known_engine_stored" if stored else "both_known"
        counts[bucket] += 1
    return counts, reasons


def classify(engine, messages):
    classifier = import_module("hermes_lcm.ingest_classifier")
    ledger = import_module("hermes_lcm.ingest_ledger")
    oracle = classifier.EngineOracle(engine)
    conn, session = oracle.store._conn, engine._session_id
    host_lineage, _ = engine._host_uid_lineage_key(session, require_complete=True)
    lineage = ledger.persisted_lineage(conn, session, ledger.lineage_key(host_lineage, session))
    snapshot = classifier.SqliteLedgerSnapshot(conn, lineage, session_id=session)
    view = classifier.build_view(snapshot.salt, messages, uid_mode=UID_MODE)
    return classifier.classify(view, snapshot, oracle, uid_mode=UID_MODE).rows


class Observation:
    def __init__(self, classify_views):
        self.classify_views = classify_views
        self.turns, self.errors, self.checkpoints = [], [], []
        self.reasons = Counter()

    def checkpoint(self, location, rows, passes=()):
        store_digest = hashlib.sha256(repr(sorted(rows.items())).encode()).hexdigest()
        self.checkpoints.append(location | {
            "row_keys": store_digest,
            "passes": [{key: value for key, value in record.items() if key != "blocked_seconds"} for record in passes],
        })

    @contextmanager
    def observe(self, engine, row_keys, messages, *, turn, phase, passes=()):
        location = {"turn": turn, "phase": phase}
        if not self.classify_views:
            yield
            self.checkpoint(location, row_keys(), passes)
            return
        before = row_keys()
        try:
            verdicts = classify(engine, messages)
            if len(verdicts) != len(messages):
                raise ValueError("classifier returned a different number of rows than the host view")
        except Exception as exc:
            self.errors.append(location | {"type": type(exc).__name__, "message": str(exc)[:120]})
            verdicts = None
        yield
        after = row_keys()
        counts = dict.fromkeys(BUCKETS, 0)
        if verdicts is None:
            counts["error"] = 1
        else:
            host_keys = [occurrence_key(digest(row), row.get("tool_calls")) for row in messages]
            added = (
                occurrence_key(row_digest, calls)
                for row_id, (conversation, session, row_digest, calls) in after.items()
                if row_id not in before and (conversation, session) == (engine._conversation_id, engine._session_id)
            )
            counts, reasons = count_rows(verdicts, host_keys, added)
            self.reasons.update(reasons)
        self.turns.append(location | counts)
        self.checkpoint(location, after, passes)

    def state(self):
        return {"turns": self.turns, "reasons": dict(self.reasons), "errors": self.errors, "checkpoints": self.checkpoints}

    def extend(self, state):
        self.turns.extend(state["turns"])
        self.reasons.update(state["reasons"])
        self.errors.extend(state["errors"])
        self.checkpoints.extend(state["checkpoints"])

    def result(self, baseline):
        differing = next((
            observed or expected
            for observed, expected in zip_longest(self.checkpoints, baseline)
            if observed != expected
        ), None)
        out = {
            "uid_mode": UID_MODE, "turns": self.turns, "reasons": dict(self.reasons), "errors": self.errors,
            "totals": {bucket: sum(turn[bucket] for turn in self.turns) for bucket in BUCKETS},
            "neutral": differing is None,
        }
        if differing is not None:
            out["first_difference"] = {name: differing[name] for name in ("turn", "phase")}
        return out
