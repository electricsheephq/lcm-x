"""One operator-armed exception to live-window selection (#3211)."""

from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
import sqlite3
import time

from .externalize import (
    _content_digest_prefix,
    extract_externalized_ref,
    is_externalized_placeholder,
    is_generated_payload_ref_name,
    load_externalized_payload,
)
from .lifecycle_state import LifecyclePublicationConflictError
from .message_content import canonical_value, normalize_content_value, only_repaired
from .store import _normalize_observed_at
from .summary_prefix import is_cover_note

logger = logging.getLogger(__name__)

_COMMAND = "/lcm doctor repair stuck-window"
_PENDING = {"armed", "applied_pending_adoption"}
_ATTEMPTS = 3
_PROOF_VERSION = 2  # Bump when proof semantics change so cached refusal_digest records re-run _prove.
_MATCH_FIELDS = ("session", "conversation", "frontier", "digests", "originals", "boundary", "carrier_nodes")


def _binding(engine):
    return getattr(engine, "_session_id", None), getattr(engine, "_conversation_id", None)


def _keys(session):
    return f"stuck_window_candidate:{session}", f"stuck_window_reset:{session}"


def load_keys(store):
    """Prime the session-key hints when opening a store, including pending work after restart."""
    try:
        rows = store.connection.execute(
            "SELECT key, CASE WHEN key GLOB 'stuck_window_candidate:*' THEN 1 "
            "WHEN json_valid(value) THEN json_extract(value, '$.state') IN ('armed', 'applied_pending_adoption') "
            "ELSE 0 END FROM metadata "
            "WHERE key GLOB 'stuck_window_candidate:*' OR key GLOB 'stuck_window_reset:*'"
        )
        return {key: bool(active) for key, active in rows}
    except sqlite3.Error:
        logger.debug("LCM stuck-window keys could not be loaded", exc_info=True)
        return {}


def _read(store, key):
    record = store.read_metadata_json(key)
    if record is not None and not isinstance(record, dict):
        raise ValueError("invalid stuck-window record")
    return record


def _delete(conn, key):
    conn.execute("DELETE FROM metadata WHERE key=?", (key,))


def _write(conn, key, record):
    conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                 (key, json.dumps(record, separators=(",", ":"))))


def _belongs(record, session, conversation):
    return record and (record.get("session"), record.get("conversation")) == (session, conversation)


def _candidate_text(candidate):
    if not candidate or not candidate.get("originals"):
        reason = candidate.get("stop_reason") if candidate else None
        return (
            "Nothing to reset. This repair covers refusals about missing row lineage. "
            "It does not cover a publication conflict (source coverage is not contiguous)."
            + (f" Recorded refusal: {reason}." if reason else "")
        )
    count = len(candidate["originals"])
    return (f"{count} matched copies, stored originals {candidate['first']}..{candidate['last']} (endpoints), "
            f"boundary={candidate['boundary']}. To arm this window, run {_COMMAND} apply.")


def _lease_for_engine(engine):
    lease_method = getattr(type(engine), "_storage_lease", None)
    return lease_method(engine) if callable(lease_method) else nullcontext()


def command(engine, *, apply=False):
    """Dry run reads just the refusal record. Apply also fences the current binding."""
    session, conversation = _binding(engine)
    if not session or not conversation:
        return "No session is loaded for this chat. Send one message, then run this again."
    if not getattr(engine, "_stuck_window_reset_enabled", False):
        return _candidate_text(None)
    store = engine._bound_store_unopened()
    if store is None:
        return _candidate_text(None)
    candidate_key, reset_key = _keys(session)
    try:
        with _lease_for_engine(engine):
            if (
                getattr(engine, "_storage_ready", False)
                and getattr(engine, "_connections_released", False)
            ):
                store = engine._store
            if store.connection is None or store.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
            ).fetchone() is None:
                return _candidate_text(None)
            if not apply:
                candidate = _read(store, candidate_key)
                return _candidate_text(candidate if _belongs(candidate, session, conversation) else None)
            with store.atomic(immediate=True):
                conn = store.connection
                if _binding(engine) != (session, conversation) or store is not engine._bound_store_unopened():
                    return _candidate_text(None)
                reset = _read(store, reset_key) or {}
                if not _belongs(reset, session, conversation):
                    reset = {}
                if reset.get("state") in _PENDING:
                    return "A reset is already pending for this window."
                candidate = _read(store, candidate_key)
                if not _belongs(candidate, session, conversation) or not candidate.get("originals"):
                    return _candidate_text(candidate if _belongs(candidate, session, conversation) else None)
                if candidate["frontier"] != engine._store_complete_frontier():
                    return _candidate_text(None)
                history = (reset.get("history", []) + [{k: v for k, v in reset.items() if k != "history"}])[-4:] if reset else []
                _write(conn, reset_key, {**candidate, "state": "armed", "attempts": 0, "history": history})
            store._stuck_window_keys.update({candidate_key: True, reset_key: True})
            logger.info("LCM stuck-window reset armed: session=%s frontier=%d rows=%d; applies on the next compaction pass",
                        session, candidate["frontier"], len(candidate["originals"]))
            return "Stuck-window reset armed for the next compaction pass."
    except (ValueError, KeyError, TypeError, sqlite3.Error):
        logger.debug("LCM stuck-window command failed", exc_info=True)
    return _candidate_text(None)


def status_lines(engine):
    session, conversation = _binding(engine)
    if not session or not getattr(engine, "_stuck_window_reset_enabled", False):
        return ()
    store = engine._bound_store_unopened()
    if store is None:
        return ()
    try:
        candidate_key, reset_key = _keys(session)
        keys = store._stuck_window_keys
        if candidate_key not in keys and reset_key not in keys:
            return ()
        with _lease_for_engine(engine):
            if (
                getattr(engine, "_storage_ready", False)
                and getattr(engine, "_connections_released", False)
            ):
                store = engine._store
            candidate = _read(store, candidate_key) if candidate_key in keys else None
            reset = _read(store, reset_key) if reset_key in keys else None
            lines = []
            if _belongs(reset, session, conversation):
                history = ", ".join(item["state"] for item in reset.get("history", []))
                lines.append(f"stuck-window reset: {reset['state']}" + (f"; previous: {history}" if history else ""))
            # Up to v0.34 a pass with nothing to compact ended in this refusal too. Only a waiting backlog is stuck.
            if (_belongs(candidate, session, conversation) and candidate["streak"] >= 1
                    and candidate.get("backlog_tokens") != 0
                    and candidate["frontier"] == engine._store_complete_frontier()):
                streak = candidate["streak"]
                unit = "time" if streak == 1 else "times"
                line = f"compaction stuck: refused {streak} {unit} in a row"
                if (first_time := candidate.get("first_time")) is not None:
                    since = datetime.fromtimestamp(first_time, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                    line += f" since {since}"
                if (backlog_tokens := candidate.get("backlog_tokens")) is not None:
                    line += f", about {backlog_tokens} tokens wait"
                lines.append(f"{line} (selected leaf chunk lacks raw store lineage)")
                if streak >= 3:
                    lines.append(f"stuck-window repair: run {_COMMAND} to inspect this window")
            return lines
    except Exception:
        logger.debug("LCM stuck-window status read failed", exc_info=True)
        return ()


def _payload(row, *, stored=False):
    """Compare storage forms without applying lossy ingest or replay transformations."""
    content = row.get("content")
    if not stored and isinstance(content, (list, dict)) and canonical_value(content) is content:
        content = normalize_content_value(content)
    calls = row.get("tool_calls")
    if not stored and calls == []:
        calls = None
    name = row.get("tool_name")
    if not stored and row.get("name") is not None:
        host_name = row["name"]
        name = host_name if name is None or name == host_name else (host_name, name)
    return json.dumps([row.get("role"), content, calls, row.get("tool_call_id"), name,
                       row.get("api_content")], ensure_ascii=False)


def _stored_payloads(engine, row):
    yield _payload(row, stored=True)
    # A large result can still be raw in the host window. Only the file named
    # by this stored row can prove its bytes, and its content must match the ref digest.
    content = row.get("content")
    if row.get("role") != "tool" or not is_externalized_placeholder(content):
        return
    ref = extract_externalized_ref(content)
    if not is_generated_payload_ref_name(ref):
        return
    payload = load_externalized_payload(ref, config=engine._config, hermes_home=engine._hermes_home)
    if (payload and payload["kind"] == "tool_result" and payload["role"] == "tool"
            and payload["session_id"] == row["session_id"] and payload["tool_call_id"] == row.get("tool_call_id")
            and isinstance(raw := payload["content"], str) and canonical_value(raw) is raw
            and ref.rsplit("_", 2)[-2] == _content_digest_prefix(raw)):
        yield _payload({**row, "content": raw}, stored=True)


def _digest(engine, row):
    return engine._retained_escape_digest(engine._message_replay_identity(row, strip_carrier=False))


def _scan(engine, view, host, full_map, frontier, leading, tail, *, retry_boundary=None, candidate=None):
    """Return one complete proof or the first failed position and reason."""
    for rows in (view, host):
        seen = set()
        for i, row in enumerate(rows):
            if id(row) in seen:
                return {}, i, "repeated_object"
            seen.add(id(row))
    carrier_nodes, carrier = [], None
    carrier_has_note = False
    if leading < len(view):
        head = view[leading]
        if head.get("role") == "user" and isinstance(head.get("content"), str):
            carrier = engine._generated_context_carrier_remainder(head)
            if carrier is not None:
                loaded_nodes = {}
                _, carrier_nodes = engine._verified_lcm_summary_prefix(head["content"], loaded_nodes=loaded_nodes)
                carrier_has_note = any(is_cover_note(loaded_nodes[node_id].summary) for node_id in carrier_nodes)
            else:
                # A pure DAG-verified summary head (no text behind it) is scaffold too; skip it so the
                # refusal proof can start at the first real row. Unverified summary-shaped text stays content.
                end, verified = engine._verified_lcm_summary_prefix(head["content"])
                if end == len(head["content"]) and verified:
                    carrier_nodes = verified
                elif head["content"].startswith(
                    ("[Recent Summary", "[Session Arc Summary", "[Durable Summary", "[Depth-")
                ):
                    return {}, leading, "no_stored_original"
    start = leading + bool(carrier_nodes)
    boundary = next((i for i in range(start, tail)
                     if (sid := full_map.get(id(view[i]))) and (
                         sid == retry_boundary if retry_boundary is not None else sid > frontier)), tail)
    boundary_id = full_map[id(view[boundary])] if boundary < tail else None
    stamp = None
    if candidate is not None:
        # Replay digests omit some exact bytes. Fingerprint those bytes and
        # the occurrence witnesses too, so changed rows get a fresh proof.
        stamp = engine._retained_escape_digest((
            _PROOF_VERSION, leading, boundary_id, carrier_nodes,
            [[(row.get("message_uid"), repr(row.get("timestamp")), _payload(row))
              for row in rows[leading:boundary + (boundary_id is not None)]] for rows in (view, host)],
        ))
        if stamp == candidate.get("refusal_digest"):
            return candidate, candidate.get("stop_position"), candidate.get("stop_reason")
    window, position, reason = _prove(engine, view, host, frontier, leading, start, boundary,
                                      boundary_id, carrier_nodes, carrier, carrier_has_note=carrier_has_note)
    if stamp is not None and reason != "read_failed":
        window["refusal_digest"] = stamp
    return window, position, reason


def _sessions(engine, session, carry=None, *, strict=False):
    if carry is None:
        carry = engine._load_compression_carry_ranges(session)
    ancestors = (
        engine._identity_anchor_chain(session, strict=True)
        if strict
        else engine._identity_anchor_chain(session)
    )
    return list(dict.fromkeys([session, *ancestors, *(s for s, _, _ in carry)]))


def _lineage_covered(lineage, sessions):
    return not lineage or ":" not in lineage or lineage.split(":", 1)[1] in sessions


def _prove(engine, view, host, frontier, leading, start, boundary, boundary_id, carrier_nodes, carrier,
           *, carrier_has_note):
    if not engine._retained_escape_memo_strict()[0]:
        return {}, leading, "read_failed"
    carry = engine._load_compression_carry_ranges()
    session, conversation = _binding(engine)
    lineage, error = engine._host_uid_lineage_key()
    if error == "read_error":
        return {}, leading, "read_failed"
    try:
        sessions = _sessions(engine, session, carry, strict=lineage is not None)
    except Exception:
        return {}, leading, "read_failed"
    if not _lineage_covered(lineage, sessions):
        return {}, leading, "read_failed"
    # Check every position before the boundary even when there is no mapped end.
    rows = view[start:boundary]
    stamps = [_normalize_observed_at(row.get("timestamp")) for row in rows]
    stamped = {stamp for stamp in stamps if stamp is not None}
    originals = engine._store.find_rows_by_observed_at(
        conversation, sessions, list(stamped), ensure_schema=False
    ) if stamped else ()
    canonical_stamps = getattr(originals, "canonical_stamps", {})
    by_stamp = defaultdict(dict)
    for row in originals:
        sid = row["store_id"]
        stamp = row["observed_at"]
        if canonical_stamps.get(sid, stamp) != stamp:
            continue
        if sid <= frontier and engine._identity_anchor_owned(row, carry):
            by_stamp[stamp][sid] = row
    uids = {r["message_uid"] for r in rows if isinstance(r.get("message_uid"), str) and r["message_uid"]}
    bindings = engine._store.stuck_window_uid_witnesses(lineage, uids, sessions=sessions)
    unstamped = {}
    unstamped_matches = None
    if None in stamps:
        ids = {bindings[uid] for row, stamp in zip(rows, stamps)
               if stamp is None and isinstance(uid := row.get("message_uid"), str) and uid in bindings}
        unstamped = {sid: row for sid, row in engine._store.get_batch(sorted(ids)).items()
                     if sid <= frontier and row["observed_at"] is None
                     and row["conversation_id"] in ("", conversation) and engine._identity_anchor_owned(row, carry)}
        if unstamped:
            unstamped_matches = engine._store.find_stuck_window_payload_matches(
                conversation, sessions, frontier, unstamped.values(), limit=2 * len(rows),
            )
            by_stamp[None].update((row["store_id"], row) for row in unstamped_matches or ()
                                  if engine._identity_anchor_owned(row, carry))
    exact = defaultdict(list)
    for stamp, matches in by_stamp.items():
        for sid, row in matches.items():
            for payload in _stored_payloads(engine, row):
                exact[stamp, payload].append(sid)

    def matches_host(i):
        return (i < len(host)
                and all(host[i].get(key) == view[i].get(key) for key in ("message_uid", "timestamp"))
                and _payload(host[i]) == _payload(view[i]))

    if carrier_nodes and not matches_host(leading):
        return {}, leading, "lossy"
    carrier_source_ids = {sid for node in carrier_nodes
                          for sid in engine._dag.source_message_ids(node, limit=frontier) if sid <= frontier}
    candidate_ids = sorted({sid for matches in by_stamp.values() for sid in matches} | carrier_source_ids)
    sources = {store_id for sid in sessions for store_id in engine._dag.covered_leaf_source_ids(sid, candidate_ids)}
    used = set()
    if carrier_nodes and carrier is not None:
        remainder = _payload({**view[leading], "content": carrier})
        read_carrier = engine._store.get_batch_chunked if carrier_has_note else engine._store.get_batch
        carrier_matches = [sid for sid, row in read_carrier(sorted(carrier_source_ids)).items()
                           if sid in sources and engine._identity_anchor_owned(row, carry)
                           and row.get("conversation_id") in ("", conversation) and _payload(row, stored=True) == remainder]
        if len(carrier_matches) != 1:
            return {}, leading, "ambiguous_original" if carrier_matches else "no_stored_original"
        used.update(carrier_matches)

    ids, digests = [], []
    for i, (row, stamp) in enumerate(zip(rows, stamps), start):
        if not matches_host(i):
            return {}, i, "lossy"
        payload = _payload(row)
        hits = exact.get((stamp, payload), ())
        uid = row.get("message_uid")
        witness = bindings.get(uid) if isinstance(uid, str) else None
        if stamp is None and (unstamped_matches is None or witness not in unstamped):
            return {}, i, "unstamped_unproven"
        if not hits:
            return {}, i, "lossy" if witness in by_stamp[stamp] else "no_stored_original"
        if len(hits) != 1:
            return {}, i, "ambiguous_original"
        sid = hits[0]
        if sid not in sources:
            return {}, i, "not_a_leaf_source"
        if witness != sid or sid in used:
            return {}, i, "ambiguous_occurrence"
        used.add(sid)
        ids.append(sid)
        digests.append(_digest(engine, row))
    if boundary_id is None or not ids:
        return {}, boundary, "no_boundary"
    return dict(session=session, conversation=conversation, frontier=frontier, digests=digests, originals=ids,
                first=ids[0], last=ids[-1], boundary=boundary_id, carrier_nodes=carrier_nodes), start, None


@dataclass
class ResetPass:
    """Facts pinned to the ingested window, independent of later leaf-list edits."""

    engine: object
    session: str
    conversation: str
    store: object
    view: list
    host: list
    record: dict
    selecting: bool = False
    refused: bool = False
    terminal: bool = False
    published: bool = False
    masked: bool = False
    retry: bool = False
    full_map: dict | None = None
    start: int = 0
    boundary: int = 0
    tail: int = 0
    refusal_proof: tuple | None = None

    @classmethod
    def after_ingest(cls, engine, view, messages, host_pairs):
        session, conversation = _binding(engine)
        if not session or not conversation:
            return None
        store = engine._bound_store_unopened()
        if store is None:
            return None
        candidate_key, reset_key = _keys(session)
        keys = store._stuck_window_keys
        if not (keys.get(candidate_key) or keys.get(reset_key)):
            return None
        try:
            reset = _read(store, reset_key) if keys.get(reset_key) else None
            entry = reset if _belongs(reset, session, conversation) and reset.get("state") in _PENDING else {}
            return cls.for_view(engine, view, messages, host_pairs, entry)
        except Exception:
            logger.debug("LCM stuck-window entry could not be read", exc_info=True)
            return None

    @classmethod
    def for_view(cls, engine, view, messages, host_pairs, entry=None):
        session, conversation = _binding(engine)
        store = engine._bound_store_unopened()
        if store is None or not session or not conversation:
            return None
        raw_rows = {id(clean): raw for raw, clean in host_pairs if only_repaired(raw, clean)}
        host = [raw_rows.get(id(row), row) for row in messages] if raw_rows else messages
        return cls(engine, session, conversation, store, view, host, entry or {})

    def _active(self):
        return (not self.engine._compress_binding_changed()
                and _binding(self.engine) == (self.session, self.conversation)
                and self.store is self.engine._bound_store_unopened())

    def _save(self, *, charge=False, terminal=None):
        candidate_key, reset_key = _keys(self.session)
        if not self._active():
            return False
        with self.store.atomic(immediate=True):
            conn = self.store.connection
            if not self._active() or _read(self.store, reset_key) != self.record:
                return False
            record = {**self.record}
            if charge:
                record["attempts"] += 1
            if terminal:
                record["state"] = terminal
                _delete(conn, candidate_key)
            _write(conn, reset_key, record)
        if terminal:
            self.store._stuck_window_keys.pop(candidate_key, None)
            self.store._stuck_window_keys[reset_key] = False
        self.record = record
        self.terminal = terminal is not None
        return True

    def direct_map(self, working):
        frontier = int(self.engine._last_compacted_store_id or 0)
        return {id(row): sid for row in working if (sid := self.full_map.get(id(row), 0)) > frontier}

    def fresh_tail_start(self, working):
        return len(working) - (len(self.view) - self.tail)

    def _window(self, *, retry=False, candidate=None):
        if self.full_map is None:
            self.full_map = self.engine._get_store_id_map_for_messages(self.view)
        leading = self.engine._leading_anchor_count(self.view)
        self.tail = self.engine._fresh_tail_start(self.view)
        if retry:
            # B is already covered. Locate its exact stored payload; the witness for the preceding run
            # and the committed leaf fence below make the retry independent of above-frontier mapping.
            boundary = self.record["boundary"]
            row = self.store.get(boundary)
            if not row:
                return {}, leading, "read_failed"
            self.full_map = dict(self.full_map)
            payloads = set(_stored_payloads(self.engine, row))
            positions = [i for i in range(leading, self.tail)
                         if _payload(self.view[i]) in payloads
                         and _normalize_observed_at(self.view[i].get("timestamp")) == row.get("observed_at")]
            if len(positions) != 1:
                return {}, leading, "no_boundary"
            if _payload(self.host[positions[0]]) not in payloads:
                return {}, leading, "lossy"
            self.full_map[id(self.view[positions[0]])] = boundary
        return _scan(self.engine, self.view, self.host, self.full_map, self.record["frontier"] if retry
                     else self.engine._store_complete_frontier(), leading, self.tail,
                     retry_boundary=self.record["boundary"] if retry else None, candidate=candidate)

    def validate(self, *, select=True):
        self.selecting = select
        if not self.record or not self._active():
            return
        try:
            if not self.record.get("originals") or not self.record.get("digests"):
                return
            exhausted = self.record["attempts"] >= _ATTEMPTS
            if select and not exhausted and not self._save(charge=True):
                return
            current = self.engine._store_complete_frontier()
            self.retry = self.record["state"] == "applied_pending_adoption"
            expected = self.record["publication_frontier"] if self.retry else self.record["frontier"]
            if current != expected:
                self._cancel("frontier")
                return
            if self.retry:
                leaf = self.engine._dag.get_node(self.record["node"])
                if (leaf is None or leaf.session_id != self.session or leaf.source_type != "messages"
                        or self.record["boundary"] > current):
                    self._cancel("publication")
                    return
                if self._copies_absent():
                    if self._save(terminal="done"):
                        logger.info("LCM stuck-window reset adopted: the host list no longer holds the %d copies",
                                    len(self.record["originals"]))
                    return
            # Adoption and cancellation also run on passes that skip selection.
            if exhausted or not select:
                return
            proof = self._window(retry=self.retry, candidate=None if self.retry else {})
            if not self.retry:
                self.refusal_proof = proof
            window, start, reason = proof
            if reason:
                logger.info("LCM stuck-window reset not applied: row at position %d failed (%s)", start, reason)
                return
            for key in _MATCH_FIELDS:
                if window[key] != self.record[key]:
                    self._cancel(key)
                    return
            self.start, self.boundary = start, start + len(window["originals"])
            # Persist the charged attempt before exposing any changed view.
            self.masked = True
            logger.warning(
                "LCM stuck-window reset: session=%s excluded=%d from this pass, stored originals %d..%d "
                "(endpoints), boundary=%d frontier=%d; the stored rows stay stored, summarised and searchable (#3211)",
                self.session, len(window["originals"]), window["first"], window["last"], window["boundary"], current,
            )
        except Exception:
            self.masked = False
            logger.info("LCM stuck-window reset not applied: row at position %d failed (read_failed)", self.start)
            logger.debug("LCM stuck-window validation failed", exc_info=True)

    def _copies_absent(self):
        digests, originals = set(self.record["digests"]), set(self.record["originals"])
        same_digest = [row for row in self.host if _digest(self.engine, row) in digests]
        uids = {row["message_uid"] for row in self.host
                if isinstance(row.get("message_uid"), str) and row["message_uid"]}
        lineage, error = self.engine._host_uid_lineage_key()
        if error == "read_error":
            raise ValueError("could not read stuck-window UID lineage")
        try:
            sessions = _sessions(self.engine, self.session, strict=lineage is not None)
        except Exception as exc:
            raise ValueError("could not read stuck-window UID lineage") from exc
        if not _lineage_covered(lineage, sessions):
            raise ValueError("could not read stuck-window UID lineage")
        witnesses = self.store.stuck_window_uid_witnesses(lineage, uids, sessions=sessions)
        return (originals.isdisjoint(witnesses.values()) and all(
            isinstance(uid := row.get("message_uid"), str) and uid in witnesses for row in same_digest
        ))

    def _cancel(self, field):
        if self._save(terminal="cancelled"):
            logger.info("LCM stuck-window reset cancelled: the window no longer matches the recorded refusal (%s)", field)

    def remember_refusal(self, *, backlog_tokens=None):
        if self.refused or self.terminal or self.published or self.masked or not self._active():
            return
        self.refused = True
        try:
            current = self.engine._store_complete_frontier()
            key = _keys(self.session)[0]
            try:
                old = _read(self.store, key) or {}
                same_frontier = _belongs(old, self.session, self.conversation) and old.get("frontier") == current
                window, position, reason = self.refusal_proof or self._window(candidate=old if same_frontier else {})
            except Exception:
                logger.debug("LCM stuck-window refusal scan failed", exc_info=True)
                window, position, reason = {}, 0, "read_failed"
            with self.store.atomic(immediate=True):
                conn = self.store.connection
                if not self._active() or self.engine._store_complete_frontier() != current:
                    return
                old = _read(self.store, key) or {}
                streak = old.get("streak", 0) if _belongs(old, self.session, self.conversation) and old.get("frontier") == current else 0
                now = time.time()
                first_time = old.get("first_time") if streak else now
                if streak == 1 and first_time is None:
                    first_time = old.get("time")  # The only refusal in an older record.
                record = {**window, "session": self.session, "conversation": self.conversation,
                          "frontier": current, "time": now, "streak": streak + 1,
                          "stop_reason": reason, "stop_position": position if reason else None}
                for field, value in (("first_time", first_time), ("backlog_tokens", backlog_tokens)):
                    if value is None:
                        record.pop(field, None)
                    else:
                        record[field] = value
                _write(conn, key, record)
            self.store._stuck_window_keys[key] = True
        except Exception:
            logger.debug("LCM stuck-window candidate could not be recorded", exc_info=True)

    def publication_record(self, node, frontier):
        return {**self.record, "state": "applied_pending_adoption",
                "node": self.record["node"] if self.published else node, "publication_frontier": frontier}

    def stage_publication(self, conn, node, frontier):
        if self.masked:
            reset_key = _keys(self.session)[1]
            row = conn.execute("SELECT value FROM metadata WHERE key=?", (reset_key,)).fetchone()
            if row is None or json.loads(row[0]) != self.record:
                raise LifecyclePublicationConflictError("stuck-window reset evidence changed before leaf publication")
            _write(conn, reset_key, self.publication_record(node, frontier))

    def publication_committed(self, node, frontier):
        if self.masked:
            self.record = self.publication_record(node, frontier)
        self.store._stuck_window_keys.pop(_keys(self.session)[0], None)
        self.published = True

    def finish(self):
        if not self._active() or self.terminal:
            return
        try:
            if (self.selecting and self.record and self.record.get("attempts", 0) >= _ATTEMPTS
                    and not (self.published or (self.masked and self.retry))):
                if self._save(terminal="expired"):
                    logger.warning("LCM stuck-window reset expired after 3 passes without a leaf or without adoption")
            elif not self.refused and not self.published:
                key = _keys(self.session)[0]
                if key not in self.store._stuck_window_keys:
                    return
                candidate = _read(self.store, key)
                if _belongs(candidate, self.session, self.conversation):
                    deleted = False
                    with self.store.atomic(immediate=True):
                        conn = self.store.connection
                        candidate = _read(self.store, key)
                        if candidate and candidate["frontier"] != self.engine._store_complete_frontier():
                            _delete(conn, key)
                            deleted = True
                        elif self.selecting and candidate and candidate["streak"]:
                            _write(conn, key, {**candidate, "streak": 0})
                    if deleted:
                        self.store._stuck_window_keys.pop(key, None)
                elif candidate is None:
                    self.store._stuck_window_keys.pop(key, None)
        except Exception:
            logger.debug("LCM stuck-window finish failed", exc_info=True)
