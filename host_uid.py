"""v0.26.0 slice A: host ``message_uid`` SHADOW bindings (design REVISION 3). After #436 decides an ingest,
each uid-bearing host dict gets one R3-3 class and the row #436 chose goes to the droppable ``host_uid_bindings``
table. #1124 reads canonical bindings for store-complete copy exclusions; #1403 also reads them
as occurrence proof for NULL-stamp audit copies. Shadow writes fail open inside foreground savepoints;
lock contention escapes to the ingest owner. Event counter keys are ``[replay.]class.outcome[.reason]``; ``skipped.no_uid`` stays in memory, so a no-uid
host writes nothing. The shadow GATE is counted per binding in the table (``first_check`` / ``disagree_seen``),
so a replayed prefix never inflates it. ``LCM_HOST_MESSAGE_UID=off`` stops capture and new bindings (see ``config.host_message_uid_mode`` for the reads it
stops and the one it does not); ``on`` also enables UID replay recognition.
From the first release, a persisted lineage key is ``<home_tag>:<root>`` (#836): one database shared by several
Hermes homes never mixes two profiles' roots of the same session id."""
from __future__ import annotations

import bisect
import hashlib
import json
import logging
import os
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from contextvars import ContextVar
from decimal import Decimal
from functools import wraps
from pathlib import Path
from typing import Any, Optional

from .config import host_message_uid_mode, host_uid_recognition_enabled
from .externalize import _content_digest_prefix, is_generated_payload_ref_name
from .externalize import _is_standalone_externalized_placeholder, extract_externalized_ref, load_externalized_payload
from .host_uid_emit import engine_uid, identity_emit_enabled
from .ingest_persisted import _is_hermes_persisted_output_marker, recover_hermes_persisted_output_with_file_stat
from .message_analysis import _tool_call_id
from .message_content import normalize_content_value
from .reconcile import (
    _HERMES_PRUNED_TOOL_PLACEHOLDER, _OOB_MESSAGE_BLOCK_RE, _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
    _PRESERVED_TODO_CONTEXT_PREFIX, _todo_annotation_span,
)
from .reconcile import _COMPACTION_COMMIT_PROOF_METADATA_PREFIX, _EXTERNALIZED_PLACEHOLDER_PREFIX
from .reconcile import _has_lossy_redacted_identity as _lossy_identity

logger = logging.getLogger(__name__)

# #1674: the task list that Hermes joins to a user message, with nothing else in it.
_WHOLE_TASK_LIST_RE = re.compile(
    re.escape(_PRESERVED_TODO_CONTEXT_PREFIX)
    + r"(?:\n(?:  )*- \[[ x>~?]\] \S[^\n]* \((?:pending|in_progress|completed|cancelled)\))+"
    + r"(?:\n\[End of preserved task list\])?")

_UID_RECOGNITION = ContextVar("_UID_RECOGNITION", default=None)


def _uid_recognition_pass(operation):
    @wraps(operation)
    def wrapped(self, *args, **kwargs):
        binding = getattr(self, "_uid_recognition_binding", None)
        if binding is None or not host_uid_recognition_enabled():
            return operation(self, *args, **kwargs)
        key = binding()
        current = _UID_RECOGNITION.get()
        if current is not None and current[0] == key:
            return operation(self, *args, **kwargs)
        token = _UID_RECOGNITION.set((key, self._uid_recognition_allowed(), {}))
        try:
            return operation(self, *args, **kwargs)
        finally:
            _UID_RECOGNITION.reset(token)
    return wrapped


HOST_UID_COUNTER_KEY = "host_uid:counters"
# Hermes (1.0.3 to 1.1.0) puts one of these in place of a stopped tool's result each time it loads the chat; the message keeps
# its id. Letter by letter: other words in that form are someone's words.
_STOPPED_TOOL_NOTICES = frozenset({
    "[Orphan recovery: interrupted side-effecting tool may have executed; its effect is UNKNOWN. Inspect state before retrying.]",
    "[Orphan recovery: interrupted read-only tool did not complete.]",
    "[Orphan recovery: this tool may have executed before Hermes stopped; its effect is UNKNOWN. Inspect current state before retrying.]",
    "[Orphan recovery: this read-only tool did not complete and had no effect.]"})
# Hermes shows one of these as the reply of a turn that its own stop ended; the stored reply is empty.
_STOPPED_TURN_NOTICES = frozenset({
    "Gateway restarting: this turn was interrupted and will not be run again. Send your message again once Hermes reconnects.",
    "Gateway shutting down: this turn was interrupted and will not be run again. Send your message again once Hermes is back."})
_MAX_UID_CHARS = 256
_MAX_LINEAGE_HOPS = 256
_FORK_MARKERS = ("_branched_from", "_delegate_from", "_reset_from")
_AGREE_OUTCOMES = {"agree", "version_new", "agree_new", "agree_bind"}
_NO_STATE_DB = (None, "unresolved")  # cached by identity: a host without state.db is not re-read
_LINEAGE_CACHE_CAP = 512  # entries; the oldest is dropped first


def _joined_new_text(content: str, parts: list) -> str:
    """#2116: ``content`` without the stored texts at its two ends. ``parts``: per joined host row its possible stored
    texts, longest first, None for a row that is not stored. The whole ``content`` where they do not fit."""
    new = [at for at, texts in enumerate(parts) if texts is None]
    rest = f"\n{content}\n"
    for texts, front in [(texts, True) for texts in parts[:new[0]]] + [(texts, False) for texts in parts[:new[-1]:-1]]:
        text = next((text for text in texts if not text or (
            rest.startswith(f"\n{text}\n") if front else rest.endswith(f"\n{text}\n"))), None)
        if text is None:
            return content
        if text:
            rest = rest[len(text) + 1:] if front else rest[:-len(text) - 1]
    return rest.strip()


def _valid_uid(value) -> bool:
    return isinstance(value, str) and 0 < len(value) <= _MAX_UID_CHARS


def _is_fork_child(row: dict) -> bool:
    """Hermes ``_is_explicit_fork_child_row(include_reset=True)``; a marker counts only when it names the parent."""
    if row.get("source") == "tool":
        return True
    cfg = row.get("model_config")
    if isinstance(cfg, str):
        try:
            cfg = json.loads(cfg)
        except ValueError:
            return False
    if not isinstance(cfg, dict):
        return False
    markers = tuple(cfg.get(key) for key in _FORK_MARKERS)
    parent_id = row.get("parent_session_id")
    return parent_id in markers if parent_id else any(marker is not None for marker in markers)


def _outcome(key: str) -> Optional[str]:
    outcome = (key.removeprefix("replay.").split(".") + [""])[1]
    return "agree" if outcome in _AGREE_OUTCOMES else "disagree" if outcome == "disagree" else None


def _around(sorted_values: list, value) -> tuple:
    """The nearest entries strictly before and after ``value`` in a sorted list (None: none)."""
    lo, hi = bisect.bisect_left(sorted_values, value), bisect.bisect_right(sorted_values, value)
    return sorted_values[lo - 1] if lo else None, sorted_values[hi] if hi < len(sorted_values) else None


def _fmt_counts(counts: dict) -> str:
    return " ".join(f"{key}={value}" for key, value in sorted(counts.items())
                    if isinstance(value, int) and value) or "(none)"


class HostUidShadowMixin:
    """Mixed into LCMEngine; reads ``self._store``, ``_state_db_path`` and the reconcile identity helpers."""

    def _uid_recognition_binding(self):
        return id(self), id(self._store), self._session_id, self._conversation_id

    def _uid_recognition_allowed(self):
        return not (self._config.ignore_message_patterns or self._load_generated_ignored_dependent_reply_records())

    def _uid_recognition_enabled(self):
        current = _UID_RECOGNITION.get()
        if current is not None and current[0] == self._uid_recognition_binding():
            return current[1]
        return host_uid_recognition_enabled() and self._uid_recognition_allowed()

    def _host_uid_lineage_key(self, session_id=None, *, require_complete=False, hermes_home=None, store=None,
                              host=None) -> tuple:
        """R3-4: ``("<home_tag>:<root>", None)``, the root by Hermes' own walk (``_session_turn_lease_key_on_conn``:
        up while the parent ended by compression and the row is no fork child), else ``(None, "read_error" |
        "unresolved")`` (no state.db, missing row, cycle, over 256 hops). ``home_tag`` (#836) = 16 hex of the
        sha256 of the original resolved state.db path. Only an unshared home can carry its tag to a new path."""
        session_id = str(self._session_id if session_id is None else session_id or "")
        cache = {} if require_complete else self.__dict__.setdefault("_host_uid_lineage_cache", {})
        try:
            path = Path(self._state_db_path(**(dict(hermes_home=hermes_home,
                db_path=store.db_path if store is not None else None) if hermes_home is not None else {})))
            store = self.__dict__.get("_store") if store is None else store
            shared = getattr(getattr(self, "_config", None), "allow_shared_database", False)
            if store is not self.__dict__.get("_store"):
                cache = {}  # Detached recovery must never reuse the foreground store's tag.
            key = (str(path), session_id)  # keyed by the home too: a profile switch changes the state.db
            if key in cache:
                return cache[key]
            found = (self._host_uid_read_lineage(path, session_id, require_complete=True) if require_complete
                     else self._host_uid_read_lineage(path, session_id, host=host) if host is not None
                     else self._host_uid_read_lineage(path, session_id))
            if found[0] is not None:  # a resolve error is a read error below, never an exception into ingest
                tag = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:16]
                if store is not None and not shared:
                    home = self._hermes_home if hermes_home is None else hermes_home
                    if home and store.db_identity == str(Path(home).resolve() / "lcm.db"):
                        try:
                            tag, record = self._host_uid_home_tag(store, found[0], tag, *found[2:])
                        except (TypeError, ValueError):  # A damaged note says nothing; the place still does.
                            record = None
                        # By lineage: another root can be read before this one binds. Kept after the write, because
                        # its transaction can still be rolled back; the next look takes it out.
                        origins = store.__dict__.setdefault("_host_uid_origins", {})
                        origins.pop(f"{tag}:{found[0]}", None)
                        if record:
                            origins[f"{tag}:{found[0]}"] = record
                found = (f"{tag}:{found[0]}", None)
        except Exception as exc:  # host DB drift: no root, no binding; counted as an error
            if require_complete:
                raise  # Ledger preparation owns its failure; do not change legacy error memory.
            self._host_uid_read_error = exc
            return None, "read_error"
        if found[0] is not None or found is _NO_STATE_DB:
            cache[key] = found
            while len(cache) > _LINEAGE_CACHE_CAP:
                cache.pop(next(iter(cache)))
        return found

    def _host_uid_read_lineage(self, path: Path, session_id: str, *, require_complete=False, host=None) -> tuple:
        """One uncached read of the lineage root. Only FileNotFoundError means a missing state.db (unresolved,
        never an error); PermissionError and every other OSError propagate as a read error, never cached."""
        try:
            os.stat(path)
        except FileNotFoundError:
            return _NO_STATE_DB
        root = None
        conn = host or sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
        conn.row_factory = sqlite3.Row
        try:
            def read(sid: str) -> Optional[dict]:
                row = conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
                return dict(row) if row else None

            current, seen = read(session_id) if session_id else None, {session_id}
            for _ in range(_MAX_LINEAGE_HOPS + 1):
                parent_id = str(current.get("parent_session_id") or "") if current else ""
                if current is None or parent_id in seen:  # missing row or a cycle: unresolved
                    break
                parent = read(parent_id) if parent_id and not _is_fork_child(current) else None
                if require_complete and parent_id and not _is_fork_child(current) and parent is None:
                    break
                if parent is None or parent.get("end_reason") != "compression":
                    root = str(current["id"])
                    break
                seen.add(parent_id)
                current = parent
            if root is not None:
                try:
                    row = conn.execute("SELECT value FROM state_meta WHERE key='store_instance_id'").fetchone()
                    if row and row[0]:
                        return root, None, hashlib.sha256(row[0].encode()).hexdigest()
                except sqlite3.OperationalError as exc:
                    if str(exc) != "no such table: state_meta":
                        raise
                # Upgraded stores can lack an instance id. The first user row can prove a move, but can change.
                try:
                    first = conn.execute("SELECT message_uid, content FROM messages WHERE session_id=? "
                                         "AND role='user' ORDER BY id LIMIT 1", (root,)).fetchone()
                except sqlite3.OperationalError as exc:
                    if not str(exc).startswith("no such "):
                        raise  # A busy database says nothing about whose it is.
                    first = None
                if first and _valid_uid(first[0]) and first[1]:
                    return root, None, hashlib.sha256(json.dumps(list(first)).encode()).hexdigest()
        finally:
            if host is None:
                conn.close()
        return (root, None) if root is not None else (None, "unresolved")

    def _host_uid_home_tag(self, store, root, at, instance=None):
        """A repair in place keeps the namespace. Only a move needs matching evidence."""
        key = "host_uid:origin:" + root
        saved = store.read_metadata_json(key)
        tag = at
        if saved is not None:
            if not isinstance(saved, dict) or not re.fullmatch("[0-9a-f]{16}", saved.get("tag") or ""):
                return at, None
            if saved.get("at") != at and (not instance or saved.get("instance") != instance):
                return at, None
            tag = saved["tag"]
        elif not instance:
            return at, None

        # A pre-marker #3972 proof also needs a canonical occurrence in this host.
        proof = None if saved else store.read_metadata_json(f"{_COMPACTION_COMMIT_PROOF_METADATA_PREFIX}:{root}")
        if (isinstance(proof, dict) and proof.get("own_store") is True and proof.get("session_id") == root
                and isinstance(proof.get("hermes_home"), str) and proof["hermes_home"]):
            previous = hashlib.sha256(str(Path(proof["hermes_home"]) / "state.db").encode()).hexdigest()[:16]
            # Ids that were stored here since the move stay the ones to use.
            if previous != tag and store._host_uid_table_exists() and not store.connection.execute(
                    "SELECT 1 FROM host_uid_bindings WHERE lineage_key=? AND kind='canonical' LIMIT 1",
                    (f"{tag}:{root}",)).fetchone():
                match = store.connection.execute(
                    "SELECT b.uid, m.content FROM messages m JOIN host_uid_bindings b USING(store_id) "
                    "WHERE m.session_id=? AND m.role='user' AND b.lineage_key=? AND b.kind='canonical' "
                    "ORDER BY m.store_id LIMIT 1", (root, f"{previous}:{root}")).fetchone()
                if match and match[1]:
                    path = Path(store.db_identity).with_name("state.db")
                    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1.0)) as host:
                        if host.execute("SELECT 1 FROM messages WHERE session_id=? AND role='user' AND "
                                        "message_uid=? AND content=? LIMIT 1", (root, *match)).fetchone():
                            tag = previous
        # Save only alongside a real binding, never from a read or a failed ingest.
        record = dict(instance=instance, tag=tag, at=at)
        return tag, None if record == saved else (key, record)

    def _mint_engine_uids(self, generated, taken=()) -> None:
        """R4-1 (B1's gate, a resolved lineage): ``[(row, kind, basis | None, proof_kind)]`` in emitted order gets
        deterministic engine uids, the ordinal counted per (kind, basis); ``basis`` None = the content's sha256.
        Pending until the compress that returns them records them; nothing else about the row changes."""
        try:
            if not generated or not identity_emit_enabled():
                return
            lineage = self._host_uid_lineage_key()[0]
            if lineage is None:
                return
            seen, pending = Counter(), self.__dict__.setdefault("_engine_uids_pending", {})
            snapshot = getattr(self._thread_context, "compress_refusal", None)
            taken = set(taken)
            for row, kind, basis, proof_kind in generated:
                basis = basis or hashlib.sha256(str(row.get("content") or "").encode("utf-8")).hexdigest()
                while (uid := engine_uid(lineage, kind, basis, seen[(kind, basis)])) in taken:
                    seen[(kind, basis)] += 1
                row["message_uid"] = uid
                seen[(kind, basis)] += 1
                if snapshot is not None:
                    snapshot["pending_uids"].setdefault(uid, pending.get(uid))
                pending[uid] = (lineage, proof_kind)
        except Exception as exc:  # fail open: an unminted row is a no-uid row, as at the base
            self._host_uid_count(Counter(errors=1), exc)

    def _host_uid_record_engine(self, emitted) -> None:
        """R4-2: the engine uids ``emitted`` carries (top level or absorbed) go to ``host_uid_bindings`` as
        ``kind='engine'``, ``store_id=0``, once per process; the shadow write path, fail-open and counted. A
        bypassed session writes no LCM state, so its marker's uid is minted but never recorded."""
        pending = self.__dict__.get("_engine_uids_pending")
        if not pending:
            return
        try:
            if self._bypasses_lcm_context_management():
                pending.clear()
                return
            done = self.__dict__.setdefault("_engine_uids_recorded", set())
            present = {uid for row in emitted if isinstance(row, dict)
                       for uid in [row.get("message_uid"), *(row.get("_absorbed_message_uids") or ())]
                       if isinstance(uid, str)}
            records: dict = defaultdict(list)
            snapshot = getattr(self._thread_context, "compress_refusal", None)
            for uid in (present & pending.keys()) - done:
                entry = pending.get(uid)  # a bypassed pass on another thread may drop its own uid meanwhile
                if entry is None:
                    continue
                lineage, proof_kind = entry
                if snapshot is not None:
                    snapshot["pending_uids"].setdefault(uid, entry)
                records[lineage].append((0, uid, "engine", proof_kind))
            for uid in (pending.keys() - present) | (pending.keys() & done):
                pending.pop(uid, None)
            for lineage, rows in records.items():
                try:
                    created_at = self._store.add_host_uid_bindings(lineage, rows)
                except Exception as exc:
                    self._host_uid_count(Counter(errors=1), exc)
                    continue
                if snapshot is not None and created_at is not None:
                    snapshot["uids"].extend((lineage, uid, created_at) for _, uid, _, _ in rows)
                for _sid, uid, _kind, _proof in rows:
                    done.add(uid)
                    pending.pop(uid, None)
        except Exception as exc:
            self._host_uid_count(Counter(errors=1), exc)

    def _host_uid_engine_uids(self, uids, *, bound_uids=None) -> set:
        """The ``uids`` that are engine uids of this lineage: the durable record (one batched lookup) plus the
        uids this engine minted and has not recorded yet. Fails open to the in-memory set."""
        uids = {uid for uid in uids if isinstance(uid, str)}
        pending = self.__dict__.get("_engine_uids_pending", {})
        recognition = self._uid_recognition_enabled()
        known = set() if recognition else uids & (pending.keys() | self.__dict__.get("_engine_uids_recorded", set()))
        try:
            lineage = self._host_uid_lineage_key()[0]
            if lineage is None:
                return known
            if recognition:
                known = {uid for uid in uids if pending.get(uid, (None,))[0] == lineage}
            if wanted := (uids - known if bound_uids is None else uids):
                durable = self._store.host_uid_bindings_for(lineage, wanted, ("engine",))
                known.update(durable)
                if bound_uids is not None:
                    bound_uids.update(durable)
        except Exception as exc:
            self._host_uid_count(Counter(errors=1), exc)
        return known

    def _host_uid_tail_cut(self, messages, row, reowned=()):
        if not self._uid_recognition_enabled() or not row or not any(_valid_uid(m.get("message_uid")) for m in messages):
            return None
        if ((lineage := self._host_uid_lineage_key()[0]) is None or row.get("session_id") != self._session_id
                or (str(row.get("conversation_id") or "").strip() not in {"", str(self._conversation_id or "")}
                    and row["store_id"] not in reowned)):
            return None
        try:
            sid = row["store_id"]
            uids = self._store.host_uid_uids_of_stores(lineage, [sid]).get(sid, set())
            carriers = [(i, m) for i, m in enumerate(messages)
                        if _valid_uid(uid := m.get("message_uid")) and uid in uids]
            if len(carriers) == 1:
                i, message = carriers[0]
                if (not message.get("_absorbed_message_uids")
                        and not self._host_uid_engine_uids({message["message_uid"]})
                        and self._host_uid_bytes_match([sid], message, {sid: row}, lossless=True) is not None):
                    return i + 1
        except Exception:
            logger.debug("LCM UID tail cut unavailable", exc_info=True)
    def _host_uid_host_uids(self, uids) -> set:
        """The uids positively bound as canonical or version in this lineage; fail open to no host uids."""
        try:
            lineage = self._host_uid_lineage_key()[0]
            if lineage is not None:
                return set(self._store.host_uid_bindings_for(lineage, {uid for uid in uids if _valid_uid(uid)}))
        except Exception as exc:
            self._host_uid_count(Counter(errors=1), exc)
        return set()

    def _host_uid_whole_scaffold(self, message, *, allow_task_list=True):
        content = message.get("content")
        if (message.get("role") not in ("assistant", "user") or not isinstance(content, str)
                or message.get("tool_calls") or message.get("tool_call_id")):
            return False
        if not allow_task_list and _PRESERVED_TODO_CONTEXT_PREFIX in content:
            return False
        if self._is_lcm_emitted_head_row(message, 2**63 - 1):
            return True
        remaining = content.lstrip()
        while remaining:
            if remaining.startswith(_PRESERVED_TODO_CONTEXT_PREFIX):
                end = _todo_annotation_span(remaining, 0)
            else:
                end = self._verified_lcm_summary_prefix_end(remaining)
            if end == len(remaining):
                return True
            if end is None or not remaining.startswith("\n\n", end):
                break
            remaining = remaining[end + 2:]
        return False

    def _host_uid_unbound_rows(self, messages, bound_uids) -> int:
        return sum((not _valid_uid(uid := row.get("message_uid")) or uid not in bound_uids)
                   and not self._host_uid_whole_scaffold(row) for row in messages)

    def _uid_placeholder_source(self, message, source):
        """Accept the canonical output of a tool result in the bound session that Hermes shows as pruned or as stopped."""
        content = message.get("content")
        if (not source or message.get("role") != "tool" or not isinstance(content, str)
                or content != _HERMES_PRUNED_TOOL_PLACEHOLDER and content not in _STOPPED_TOOL_NOTICES
                or source.get("session_id") != self._session_id or source.get("role") != "tool"
                or source.get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER
                or not (call_id := message.get("tool_call_id")) or source.get("tool_call_id") != call_id):
            return None
        name = message.get("tool_name") or message.get("name")
        if not name or not source.get("tool_name") or source["tool_name"] == name:
            return source

    def _host_uid_resolve(self, messages, identities=None, *, excluded=(), prefix_only=False, fetched=None,
                          bound_uids=None, held=None, avoid=(), reowned=(), defer_tool_segments=False, call_names=False):
        """Resolve durable occurrences and optionally report placeholder versions superseded by their source.

        The receipt replay and the session-id window's UID prefix and post-cursor resolves pass validated
        ``reowned`` IDs. Those rows must still belong to this session's lineage.
        Receipt replay defers the tool segment check until it combines UID and stamp matches.
        ``call_names``: ``_host_uid_named``.
        """
        if not self._uid_recognition_enabled():
            return {}
        uids = [m.get("message_uid") for m in messages]
        wanted = {uid for uid in uids if _valid_uid(uid)}
        if not wanted or prefix_only and not _valid_uid(uids[0]) or (lineage := self._host_uid_lineage_key()[0]) is None:
            return {}
        try:
            bindings = self._store.host_uid_bindings_for(lineage, wanted)
            if bound_uids is not None:
                bound_uids.update(bindings)
            engine = (self._host_uid_engine_uids(wanted, bound_uids=bound_uids)
                      if prefix_only or identities is not None else set())
            fetched = {} if fetched is None else fetched
            resolved, claimed, placeholder_versions = {}, set(excluded), {}
            self._host_uid_fetch({sid for items in bindings.values() for sid, _kind in items}, fetched)
            carry = self._load_compression_carry_ranges() if fetched else ()
            conversation = {"", str(self._conversation_id or "")}
            owned = {sid: row for sid, row in fetched.items() if row and self._identity_anchor_owned(row, carry)
                     and (str(row.get("conversation_id") or "").strip() in conversation or sid in reowned)}
            owner = 0  # the last row that is no result
            for idx, (uid, message) in enumerate(zip(uids, messages)):
                owner = owner if message.get("role") == "tool" else idx
                if _valid_uid(uid) and not message.get("_absorbed_message_uids"):
                    identity = (identities if identities is not None else messages)[idx]
                    if uid in engine:
                        if (self._host_uid_whole_scaffold(identity) or identity.get("role") == "system"
                                and self._is_verified_replay_scaffold_message(identity)):
                            resolved[idx] = None
                        elif prefix_only:
                            break
                        continue
                    candidates = [(sid, kind) for sid, kind in bindings.get(uid, ()) if sid in owned and sid not in claimed]
                    hit = next((sid for sid, kind in candidates
                                if kind == "canonical" and sid not in avoid
                                and self._uid_placeholder_source(message, owned[sid])), None)
                    if hit is not None and held is not None:
                        placeholder_versions[idx] = {sid: hit for sid, _ in candidates
                                                     if owned[sid].get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER}
                    if hit is None and candidates:
                        ids = [sid for sid, _ in candidates]
                        hit = self._host_uid_bytes_match(
                            ids, identity, self._host_uid_named(message, resolved.get(owner), {sid: owned[sid] for sid in ids})
                            if call_names else owned, lossless=True)
                    if hit is None and avoid:
                        hit = next((sid for sid, kind in candidates if kind == "canonical" and sid in avoid
                                    and self._uid_placeholder_source(message, owned[sid])), None)
                    if hit is not None:
                        resolved[idx] = owned[hit]
                        claimed.add(hit)
                        continue
                if prefix_only:
                    break
            if resolved and not defer_tool_segments and (
                    identities is not None or prefix_only and len(resolved) < len(messages)):
                visible = [i for i, m in enumerate(messages) if not self._matches_ignore_message_patterns(m)]
                hits = {j for j, i in enumerate(visible) if i in resolved}
                self._identity_anchor_tool_segments([messages[i] for i in visible], 0, hits,
                    {j: [resolved[i]] for j, i in enumerate(visible) if resolved.get(i)})
                for j in set(range(len(visible))) - hits:
                    resolved.pop(visible[j], None)
            if held is not None:
                for idx in resolved.keys() & placeholder_versions.keys():
                    held.update(placeholder_versions[idx])
            return resolved
        except Exception:
            logger.debug("LCM host UID recognition unavailable", exc_info=True)
            return {}

    def _host_uid_named(self, message, call, rows) -> dict:
        """#2886: ``rows`` ({store id: tool row}), a row stored without its tool's name with the name that the stored ``call``
        gives it. Only where Hermes says the same name, and only for the look before the write in ``shadow`` mode, which compares
        a message with its own row. Nothing is written: with a name in the store, a later call that comes under the same call id
        after a compaction would be taken for this one by its text, and lost."""
        name = message.get("tool_name") or message.get("name")
        return {sid: {**row, "tool_name": name} if name and call and self._missing_tool_name_matches(
            [call, row], 1, message.get("tool_call_id"), name) else row for sid, row in rows.items()}

    def _host_uid_restored(self, row, key, hermes_home=None):
        """A stored row's content or tool calls with their ingest placeholders restored."""
        target = dict(session_id=str(row.get("session_id") or self._session_id or ""),
                      **(dict(hermes_home=hermes_home) if hermes_home is not None else {}))
        value = row.get(key)
        if key != "content":
            return self._restore_ingest_payload_placeholders_in_value(value or [], **target)
        return self._restore_ingest_payload_placeholders_in_content_identity(value, **target) if isinstance(value, str) else None

    @staticmethod
    def _literal_tool_calls(calls) -> list:
        """The calls by id, name and arguments. The arguments' own JSON is read once; its strings and numbers stay exact."""
        out = []
        for call in calls or ():
            function = call.get("function") or call
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments, parse_float=Decimal)
                except ValueError:
                    arguments = [arguments]
            out.append((_tool_call_id(call), function.get("name"), json.dumps(arguments, sort_keys=True, default=repr)))
        return out

    def _host_uid_pointed_text(self, text, call_id):
        """The result of this call in the file ``text`` is nothing but a pointer to, else None."""
        ref = extract_externalized_ref(text) if _is_standalone_externalized_placeholder(text) else None
        payload = load_externalized_payload(ref, config=self._config, hermes_home=self._hermes_home) if ref else None
        return payload["content"] if payload is not None and payload["tool_call_id"] == call_id else None

    @staticmethod
    def _host_uid_shows_notice(message, stored) -> bool:
        """#3802: whether Hermes shows its own notice for the stored row: a stopped tool's result, or a reply that never came."""
        role, content = message.get("role"), message.get("content")
        if role != stored.get("role") or not isinstance(content, str) or message.get("tool_calls"):
            return False
        if role == "tool":
            return content in _STOPPED_TOOL_NOTICES and message.get("tool_call_id") == stored.get("tool_call_id")
        return (role == "assistant" and content in _STOPPED_TURN_NOTICES
                and not stored.get("content") and not stored.get("tool_calls"))

    def _host_uid_says_the_same(self, row, stored) -> bool:
        """#1674: whether ``row`` may stay out of the store for good because ``stored`` holds all that it says. The replay
        identity, which found the stored row, also passes over differences that a person can make."""
        if self._uid_placeholder_source(row, stored):
            return True
        if row.get("role") != stored.get("role") or (row.get("tool_call_id") or "") != (stored.get("tool_call_id") or ""):
            return False
        if self._literal_tool_calls(row.get("tool_calls")) != self._literal_tool_calls(
                self._host_uid_restored(stored, "tool_calls")):
            return False
        content = normalize_content_value(row.get("content")) or ""
        text = self._host_uid_restored(stored, "content") or ""
        if content == text:
            return True
        if row.get("role") == "tool":
            # Nothing but a pointer to a file of ours: the stored row of a large result, and the list's row once a
            # compaction shortened the result there (#3073). What the file holds counts.
            pointed = [self._host_uid_pointed_text(value, row.get("tool_call_id")) for value in (content, text)]
            if pointed == [None, None]:
                return False
            if pointed[0] is None and _is_hermes_persisted_output_marker(content):  # Hermes sends a pointer too
                recovered = recover_hermes_persisted_output_with_file_stat(content, hermes_home=self._hermes_home)
                content = recovered[0] if recovered else content
            content, text = (value if found is None else found for value, found in zip((content, text), pointed))
            return content == text
        if row.get("role") != "user":
            return False
        texts, rewritten = [text], self._host_rewrite_override_content(stored)
        if rewritten is not None:  # what the host made of the prompt later (#498): the same words, edge whitespace apart
            rewritten = self._host_uid_restored({**stored, "content": rewritten}, "content") or ""
            texts += [rewritten] if rewritten.strip() == text.strip() else []
        return any(content == text or text and content.startswith(text + "\n\n")
                   and _WHOLE_TASK_LIST_RE.fullmatch(content, len(text) + 2) for text in texts)

    def _host_uid_own_block(self, message, bound=None) -> bool:
        """LCM's own summary block, with nothing behind it but messages that are stored: what each joined id names says
        literally the next part of the text (#1286). No summary twice (then one is quoted). Only as a user row: a
        compaction cannot pass over an assistant one that has no stored row (#3425)."""
        text, joined = message.get("content"), message.get("_absorbed_message_uids") or ()
        if message.get("role") != "user" or not isinstance(text, str):
            return False
        if text.startswith(front := _PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n"):  # the preserved task, then our summary
            for header in self._LCM_SUMMARY_PART_HEADER_RE.finditer(text, len(front) + 7):
                task = {"role": "user", "content": text[len(front):header.start() - 7]}
                if (text.startswith("\n\n---\n\n", header.start() - 7)
                        and self._matches_stored_objective_source(task, self._store_complete_frontier())):
                    text = text[header.start():]
                    break
        end, nodes = self._verified_lcm_summary_prefix(text)
        if end is None or len(set(nodes)) != len(nodes):
            return False
        carry, reowned = (self._load_compression_carry_ranges(), self._reowned_receipt_store_ids()) if joined else ((), ())
        conversation = {"", str(self._conversation_id or "")}  # the compactions of another one never read the row
        for uid in joined:
            rows = self._store.get_batch([sid for sid, _kind in (bound or {}).get(uid, ())]).values()
            row = next((row for row in rows if row["role"] == "user" and self._identity_anchor_owned(row, carry) and (
                str(row.get("conversation_id") or "").strip() in conversation or row["store_id"] in reowned)), None)
            if row is None or len({(one["content"] or "").rstrip() for one in rows}) > 1:  # edited: which text is meant?
                return False
            said = [said for said in (row["content"] or "", (row["content"] or "").rstrip())  # Hermes cuts blanks off the end
                    if text.startswith(f"\n\n{said}", end) and text[end + 2 + len(said):][:2] in ("", "\n\n")]
            if not said:
                return False
            end += 2 + len(said[0])
        return end == len(text)

    def _host_uid_known_rows(self, messages, identities, rows, remainders=()) -> set:
        """#1674, last look before the write, in the default ``shadow`` mode too: which of ``rows``, the (index, row) pairs
        about to be stored, a stored row with the same host id already says literally. The host keeps a message's id
        when it writes the row anew with another time. Any doubt and any fault stores the row, as before; so does one of
        ``remainders``, the rows that hold only the new part of a message. ``on`` has decided every other row before, with
        what other rows claimed left out: there only joined rows are looked at, those of Hermes with their results (#2116)
        and our summary (#1286)."""
        try:
            if (mode := host_message_uid_mode()) == "off":
                return set()
            coming, rows = {idx for idx, _row in rows}, [(idx, row) for idx, row in rows if idx not in remainders]
            wanted = {uid for idx, _row in rows if _valid_uid(uid := messages[idx].get("message_uid"))}
            # Only a joined row that is about to be stored: one that stays in the list would have every ingest read the whole chat.
            joined = {idx: [m.get("message_uid"), *absorbed] for idx, _row in rows if (m := messages[idx]).get("role") == "assistant"
                      and isinstance(absorbed := m.get("_absorbed_message_uids"), (list, tuple)) and absorbed
                      and all(_valid_uid(uid) for uid in (m.get("message_uid"), *absorbed))}
            if mode == "on" and not (joined or any(messages[idx].get("_absorbed_message_uids") for idx, _row in rows)):
                return set()
            wanted.update(uid for uids in joined.values() for uid in uids)
            wanted.update(uid for idx, _row in rows for uid in messages[idx].get("_absorbed_message_uids") or () if _valid_uid(uid))
            if not wanted or (lineage := self._host_uid_lineage_key()[0]) is None:
                return set()
            pending = self.__dict__.get("_engine_uids_pending", {})
            ours = {uid for uid in wanted if pending.get(uid, (None,))[0] == lineage}
            ours.update(self._store.host_uid_bindings_for(lineage, wanted, ("engine",)))
            bound = self._store.host_uid_bindings_for(lineage, wanted)
            if not (ours or bound) or not self._uid_recognition_allowed():
                return set()
            known = {idx for idx, _row in rows
                     if messages[idx].get("message_uid") in ours and self._host_uid_own_block(messages[idx], bound)}
            if not bound or mode == "on" and not joined:
                return known
            token = _UID_RECOGNITION.set((self._uid_recognition_binding(), True))
            try:
                # A joined call row is proven below: only then is its tool segment whole or not.
                resolved = self._host_uid_resolve(messages, identities, reowned=self._reowned_receipt_store_ids(),
                                                  defer_tool_segments=bool(joined), call_names=mode == "shadow")
            finally:
                _UID_RECOGNITION.reset(token)
            about = dict(rows)
            held = {idx: stored for idx, stored in resolved.items() if stored is not None
                    and (idx not in about or self._host_uid_says_the_same(about[idx], stored))}
            held.update(self._host_uid_joined_known(messages, joined, bound, ours))
            hits = set(held)
            self._identity_anchor_tool_segments(messages, 0, hits, {idx: [held[idx]] for idx in hits})
            if mode == "on":
                owner = 0  # the last row that is no result
                hits = {idx for idx, m in enumerate(messages) if (owner := owner if m.get("role") == "tool" else idx) in joined and idx in hits}
            known |= hits & about.keys()
            first_new = min(coming - known, default=len(messages))
            for start in [idx for idx in known if messages[idx].get("tool_calls")
                          and (idx > first_new or held[idx].get("session_id") != self._session_id)]:
                end = start + 1
                while end < len(messages) and messages[end].get("role") == "tool":
                    end += 1
                if any(idx in coming and idx not in known for idx in range(start, end)):
                    # The new result would stand behind another new message or in another session than its call.
                    known.difference_update(range(start, end))
            if known:
                logger.info("LCM host-uid: %d rows are known by their host id and not stored again", len(known))
            return known
        except Exception:
            logger.debug("LCM host UID look before the write unavailable", exc_info=True)
            return set()

    def _host_uid_calls_stored(self, calls, rows) -> bool:
        """Whether the stored ``rows`` hold every one of ``calls`` with its name and arguments, each as often as it comes."""
        return not Counter(self._literal_tool_calls(calls)) - Counter(
            call for row in rows for call in self._literal_tool_calls(self._host_uid_restored(row, "tool_calls")))

    def _host_uid_texts(self, rows) -> list:
        """What the stored ``rows`` say, stripped as Hermes strips what it joins, the longest text first."""
        return sorted({(self._host_uid_restored(row, "content") or "").strip() for row in rows}, key=len, reverse=True)

    def _host_uid_part_texts(self, parts) -> list:
        """``_host_uid_texts`` per part of a joined row, None for a part without a stored row. Several ids can name the same
        stored rows (messages that were stored together): the first says their text, the others — and any stored part already
        spanned between them (#3927) — nothing."""
        ids = [{row["store_id"] for row in part} for part in parts]
        last = {sid: at for at, sids in enumerate(ids) for sid in sids}
        seen: set = set()
        cover_end = -1
        out = []
        for at, part in enumerate(parts):
            if not part:
                out.append(None)
            elif at < cover_end or ids[at] <= seen:
                out.append([""])
            else:
                out.append(self._host_uid_texts(part))
            seen |= ids[at]
            for sid in ids[at]:
                if last[sid] > cover_end:
                    cover_end = last[sid]
        return out

    def _host_uid_joined_match(self, message, parts):
        """A stored row of ``parts`` that proves ``message`` is already stored whole or in parts, else None."""
        content = message.get("content")
        if not isinstance(content, str):
            return None
        rows = list({row["store_id"]: row for part in parts for row in part}.values())
        found = [row for row in rows if self._host_uid_says_the_same(message, row)]
        if not found and all(parts) and self._host_uid_calls_stored(message.get("tool_calls"), rows):
            found = [row for row in rows if self._host_uid_texts([row])[0] == _joined_new_text(
                content.strip(), self._host_uid_part_texts([[] if row in part else part for part in parts]))]
        return found[0] if found else None

    def _host_uid_joined_known(self, messages, joined, bound, ours) -> dict:
        """#2116: ``{index: a stored row}`` for the assistant rows Hermes joined from other rows of its own that are stored
        already: as one row that is literally the same, or in parts. In parts, the stored rows hold the row's calls
        literally, and one of them holds what ``_joined_new_text`` leaves of the text without the others."""
        out, fetched = {}, {}
        self._host_uid_fetch({sid for uids in joined.values() for uid in uids for sid, _kind in bound.get(uid, ())}, fetched)
        for idx, uids in joined.items():
            message = messages[idx]
            if not ours.isdisjoint(uids) or not isinstance(message.get("content"), str):
                continue
            parts = [[row for sid, _kind in bound.get(uid, ()) if (row := fetched.get(sid))] for uid in uids]
            found = self._host_uid_joined_match(message, parts)
            if found is not None:
                out[idx] = found
        return out

    def _host_uid_joined_asks(self, messages, joined, bound) -> dict:
        """#3802: ``{id(row): the ids of its stored rows}`` for each user row Hermes joined, a delivery and the question after
        it, whose stored rows in this order, with the blank line Hermes puts between them, are its text to the letter."""
        out = {}
        for idx, uids in joined.items():
            rest, rows = messages[idx].get("content"), self._store.get_batch([sid for uid in uids for sid, _kind in bound.get(uid, ())])
            if not isinstance(rest, str) or len(rows) < 2:
                continue
            rest += "\n\n"
            for held in ([rows[sid] for sid, _kind in bound[uid] if sid in rows] for uid in uids if uid in bound):
                texts = [text for row in held for text in (self._host_rewrite_override_content(row), self._host_uid_restored(row, "content")) if text]
                rest = next((rest[len(text) + 2:] for text in texts if rest.startswith(f"{text}\n\n")), None)
                if rest is None:
                    break
            if rest == "":
                out[id(messages[idx])] = set(rows)
        return out

    def _host_uid_joined_parts(self, messages, *, through=None) -> dict:
        """#2116: ``{id(row): the ids of its stored rows}`` for each row Hermes joined that is stored in parts only."""
        joined = {idx: [m.get("message_uid"), *absorbed] for idx, m in enumerate(messages) if m.get("role") in ("assistant", "user")
                  and isinstance(absorbed := m.get("_absorbed_message_uids"), (list, tuple)) and absorbed
                  and all(_valid_uid(uid) for uid in (m.get("message_uid"), *absorbed))}
        try:
            if not joined or host_message_uid_mode() == "off" or (lineage := self._host_uid_lineage_key()[0]) is None:
                return {}
            bound = self._store.host_uid_bindings_for(lineage, {uid for uids in joined.values() for uid in uids})
            if not bound or not self._uid_recognition_allowed():
                return {}
            if through is not None and host_message_uid_mode() == "on":
                # Prove the words again without later child copies. A child edit cannot stand for a parent part.
                later = {sid for links in bound.values() for sid, _ in links if sid > through}
                rows = self._store.get_batch_chunked(sorted(later)) if later else {}
                foreign = {sid for sid, row in rows.items() if row["session_id"] != self._session_id}
                bound = {uid: [link for link in links if link[0] not in foreign] for uid, links in bound.items()}
            asks = {idx: joined.pop(idx) for idx in list(joined) if messages[idx]["role"] == "user"}
            known = self._host_uid_joined_known(messages, joined, bound, set())
            return self._host_uid_joined_asks(messages, asks, bound) | {
                id(messages[idx]): {sid for uid in joined[idx] for sid, _kind in bound[uid]} for idx, row in known.items()
                if not self._host_uid_says_the_same(messages[idx], row)}
        except Exception:
            logger.debug("LCM host UID look at joined rows unavailable", exc_info=True)
            return {}

    def _host_uid_capture(self, messages, identity_messages, start: int, cursor: int, plan, tool_segment,
                          session_id=None, *, store=None):
        """Read the uids off the HOST dicts after #436 decided and before the INSERT drops unknown keys."""
        if host_message_uid_mode() == "off":
            return None
        try:
            decided = set(range(max(0, start), len(messages))) | set((plan or {}).get("matched") or ())  # F3: + prefix
            values = {idx: messages[idx].get("message_uid") for idx in sorted(decided) if idx < len(messages)}
            entries = {idx: value for idx, value in values.items() if value is not None}
            return {"entries": entries, "no_uid": len(values) - len(entries), "messages": messages,
                    "identity": identity_messages, "cursor": cursor, "plan": plan or {},
                    "tool_segment": set(tool_segment or ()), "session_id": session_id}
        except Exception as exc:
            self._host_uid_count(Counter(errors=1), exc, **(dict(store=store) if store is not None else {}))
            return None

    def _host_uid_shadow(self, capture, stored_at=None, remainders=(), *, store=None, hermes_home=None) -> None:
        """Classify and bind one ingest's decided dicts; ``stored_at`` = {index: new store id}."""
        if capture is None:
            return
        target = {} if store is None else dict(store=store)
        delta, error = Counter({"skipped.no_uid": capture["no_uid"]}), None
        try:
            with self._ingest_evidence(**target):
                error = self._host_uid_classify(capture, stored_at or {}, set(remainders or ()), delta, store=store, hermes_home=hermes_home)
        except Exception as exc:
            self._raise_ingest_busy(exc, **target)
            if not (getattr(self, "_ingest_read_only", None) is not None
                    and str(exc) == "session-end evidence deferred"):
                delta["errors"] += 1
                error = exc
        try:
            self._host_uid_count(delta, error, **target)
        except Exception as exc:  # Shadow counting remains best-effort.
            self._raise_ingest_busy(exc, **target)
            logger.debug("LCM host-uid count failed")

    def _host_uid_classify(self, capture, stored_at: dict, remainders: set, delta: Counter, *, store=None, hermes_home=None):
        """An unmatched composite with an externalized constituent is unverified, without gate checks."""
        valid = {idx: uid for idx, uid in capture["entries"].items() if _valid_uid(uid)}
        delta["skipped.invalid_uid"] += len(capture["entries"]) - len(valid)
        if not valid:
            return None
        try:
            lineage, problem = self._host_uid_lineage_key(capture["session_id"],
                **(dict(hermes_home=hermes_home, store=store) if hermes_home is not None else {}))
        except Exception as exc:
            delta["errors"] += 1
            return exc  # Host ancestry unavailable: preserve the standalone no-binding decision.
        if lineage is None:
            delta[f"skipped.no_lineage_root.{problem}"] += len(valid)
            if problem == "read_error":
                delta["errors"] += 1
                return getattr(self, "_host_uid_read_error", None)
            return None
        target = {} if store is None else dict(store=store)
        store, messages, identity = self._store if store is None else store, capture["messages"], capture["identity"]
        plan, cursor = capture["plan"], capture["cursor"]
        replayed, matched = plan.get("replayed") or set(), plan.get("matched") or {}

        def absorbed(message) -> list:
            values = message.get("_absorbed_message_uids")
            return [uid for uid in values if _valid_uid(uid)] if isinstance(values, (list, tuple)) else []

        present = {uid for idx, uid in valid.items() for uid in [uid, *absorbed(messages[idx])]}
        bindings, engine = store.host_uid_bindings_for(lineage, present), set(
            store.host_uid_bindings_for(lineage, present, ("engine",)))
        by_store: dict = defaultdict(set)  # store_id -> uids bound to it (F6: built once, kept current)
        for uid, items in bindings.items():
            for sid, _kind in items:
                by_store[sid].add(uid)
        fetched = capture.get("fetched") or {}
        self._host_uid_fetch(by_store, fetched, **target)  # one batched read for the whole decided range
        targets = {idx: int(matched[idx][0]["store_id"]) for idx in valid
                   if idx not in stored_at and len(matched.get(idx) or ()) == 1}
        held = store.host_uid_uids_of_stores(lineage, set(targets.values()))
        writes, checks, aliases = [], [], []

        def bind(store_id, uid, kind, proof) -> None:
            writes.append((store_id, uid, kind, proof))
            bindings.setdefault(uid, []).append((int(store_id), kind))
            by_store[int(store_id)].add(uid)

        for idx, uid in sorted(valid.items()):
            stored = stored_at.get(idx)
            rows = matched.get(idx) if stored is None or idx in remainders else None
            if engine & {uid, *absorbed(messages[idx])}:  # GENERATED (R3-3 class 2): events only, no gate check
                delta[self._host_uid_generated(uid, absorbed(messages[idx]), engine, bindings, rows, stored,
                                               idx in remainders)] += 1
                continue
            if stored is not None and (joined := (plan.get("joined") or {}).get(idx)):  # #2116: the new text's own ids
                delta["unbound.agree_new"] += 1
                for part in joined[1]:
                    bind(stored, part, "canonical", "stored_new")
                continue
            if idx in remainders or (rows and len(rows) > 1):  # COMPOSITE / REMAINDER (F3: prefix included)
                ids = {int(row["store_id"]) for row in rows or ()} | ({int(stored)} if stored is not None else set())
                agree = all(not bindings.get(present) or ids & {sid for sid, _k in bindings[present]}
                            for present in [uid, *absorbed(messages[idx])])
                outcome = "agree" if agree else "disagree"
                delta[f"composite.{outcome}.remainder" if idx in remainders else f"replay.composite.{outcome}"] += 1
                continue
            bound = [sid for sid, _kind in bindings.get(uid, ())]
            canonical = next((sid for sid, kind in bindings.get(uid, ()) if kind == "canonical"), bound[0] if bound else None)
            unmapped = not rows and stored is None and (idx < cursor or idx in capture["tool_segment"] or idx in replayed)
            if bound:  # BOUND: compared against the payload-matching version (R1-1); the gate marks that binding
                detached = dict(store=store, hermes_home=hermes_home, session_id=capture["session_id"],
                                conversation_id=capture["conversation_id"]) if hermes_home is not None else {}
                hit = None if rows else self._host_uid_bytes_match(
                    bound, identity[idx], fetched, saved_form=stored is None, **detached)
                lossy = not rows and stored is None and _lossy_identity(self._message_replay_identity(identity[idx], **detached))
                if stored is not None:  # VERSION_NEW is an event only; a stored duplicate is a replay check
                    delta["bound.disagree.stored_despite_match" if hit is not None else "bound.version_new"] += 1
                    if hit is not None:
                        checks.append((uid, hit, False))
                        # A parent match cannot stand for the child's copy after a carry edit (#3304).
                        # An undo needs its own A even if B is bound. A second A stays a hidden-copy candidate.
                        session = self._session_id if capture["session_id"] is None else capture["session_id"]
                        if (host_uid_recognition_enabled() and not absorbed(messages[idx])
                                and fetched[hit]["session_id"] != session):
                            own = [sid for sid in bound if (fetched.get(sid) or {}).get("session_id") == session]
                            if not own or self._host_uid_bytes_match(own, identity[idx], fetched,
                                                                    saved_form=False, **detached) is None:
                                bind(stored, uid, "version", "version_new")
                    else:
                        bind(stored, uid, "version", "version_new")
                elif rows:  # #436 replayed onto one row: AGREE when it is a row bound to this uid
                    target = int(rows[0]["store_id"])
                    delta["replay.bound.agree.replay" if target in bound else "replay.bound.disagree.replay_other_row"] += 1
                    checks.append((uid, target if target in bound else canonical, target in bound))
                elif unmapped and lossy:  # a digest-free redaction collapsed the identity: equality proves nothing
                    delta["replay.composite.unverified.lossy" if absorbed(messages[idx]) else "replay.bound.unverified.lossy"] += 1
                elif unmapped and hit is None and (merge := self._host_uid_lcm_merge(
                        messages[idx], [uid, *absorbed(messages[idx])], bindings, fetched, identity[idx],
                        **(dict(hermes_home=hermes_home) if hermes_home is not None else {}))):
                    delta["replay.composite.agree.lcm_merge"] += 1  # LCM's own site-1 merge (R3-2)
                    checks.extend((part, sid, True) for part, sid in merge)
                elif unmapped and hit is None and absorbed(messages[idx]) and any(  # a constituent bound to stubs only
                        bindings.get(part) and all(self._protected_message_uses_raw_payload_active_stub(
                            fetched.get(sid) or {}) for sid, _kind in bindings[part])
                        for part in [uid, *absorbed(messages[idx])]):
                    delta["replay.composite.unverified.externalized"] += 1
                elif unmapped:  # a replay with no row map: AGREE when a bound row holds these bytes
                    delta["replay.bound.agree.prefix_replay" if hit is not None else "replay.bound.disagree.prefix_replay"] += 1
                    checks.append((uid, canonical if hit is None else hit, hit is not None))
                else:
                    delta["skipped.not_stored"] += 1
            elif stored is not None:  # UNBOUND
                delta["unbound.agree_new"] += 1
                bind(stored, uid, "canonical", "stored_new")
            elif rows:
                target = targets[idx]
                if (held.get(target, set()) | by_store.get(target, set())) - {uid}:
                    aliases.append((idx, uid, target))
                else:
                    delta["replay.unbound.agree_bind"] += 1
                    bind(target, uid, "canonical", "anchor_replay")
            else:
                delta["replay.skipped.unmapped_replay" if unmapped else "skipped.not_stored"] += 1
        store.add_host_uid_bindings(lineage, writes)
        origin = store.__dict__.get("_host_uid_origins", {}).get(lineage) if writes else None
        if origin and store.read_metadata_json(origin[0]) != origin[1]:
            store.write_metadata_json([origin[0]], json.dumps(origin[1]))
        store.record_host_uid_checks(lineage, checks)
        if aliases:
            self._host_uid_alias_candidates(lineage, capture, stored_at, matched, bindings, fetched, aliases, delta)
        return None

    @staticmethod
    def _host_uid_generated(uid, absorbed, engine, bindings, rows, stored, remainder) -> str:
        """A dict naming an engine uid: AGREE when #436 stored and mapped nothing for it, ``.remainder`` for a
        carrier whose user remainder is the row its absorbed host uids are bound to (already stored, or the one
        #436 stored; every mapped row a row of those uids, else ``mapped_extra``); else DISAGREE. Nothing stored
        or mapped is the correct outcome for a generated row: the metric measures LCM storing or mapping its own
        rows wrongly, not recognition alone."""
        hosts = [u for u in [uid, *absorbed] if u not in engine]
        host_rows = {sid for h in hosts for sid, _k in bindings.get(h, ())}
        mapped = {int(row["store_id"]) for row in rows or ()}
        if stored is None and not mapped:
            return "generated.agree.remainder" if hosts and all(bindings.get(h) for h in hosts) else "generated.agree"
        if stored is not None and not remainder:
            return "generated.disagree.stored"
        if mapped - host_rows:  # #436 mapped a row no absorbed host uid names (a stored generated row: #534)
            return "generated.disagree.mapped_extra"
        ids = mapped | ({int(stored)} if stored is not None else set())
        if hosts and all(not bindings.get(h) or ids & {sid for sid, _k in bindings[h]} for h in hosts):
            return "generated.agree.remainder"
        return "generated.disagree.remainder"

    def _host_uid_fetch(self, store_ids, fetched: dict, *, store=None) -> None:
        """Rows cached across one ingest: one batched, chunked read of the ids not fetched yet."""
        missing = sorted({int(sid) for sid in store_ids if int(sid) not in fetched})
        fetched.update({sid: None for sid in missing})
        for start in range(0, len(missing), 500):
            fetched.update((self._store if store is None else store).get_batch(missing[start:start + 500]))

    def _host_uid_bytes_match(self, store_ids, identity_message, fetched: dict, *, store=None, hermes_home=None,
                              session_id=None, conversation_id=None, lossless=False, saved_form=True) -> Optional[int]:
        """The first bound row holding this dict's payload (its stored or host-rewrite form), else None."""
        if any(int(sid) not in fetched for sid in store_ids):
            self._host_uid_fetch(store_ids, fetched, **(dict(store=store) if store is not None else {}))
        target = {} if store is None else dict(store=store, hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id)
        identity = self._message_replay_identity(identity_message, strip_carrier=False, **target)
        if lossless and _lossy_identity(identity):
            return None
        if lossless:
            content = normalize_content_value(identity_message.get("content")) or ""
            blocks = Counter(_OOB_MESSAGE_BLOCK_RE.findall(content))
            store_ids = [sid for sid in store_ids if blocks == Counter(_OOB_MESSAGE_BLOCK_RE.findall(
                normalize_content_value((fetched.get(int(sid)) or {}).get("content")) or ""))]
        hit = next((int(sid) for sid in store_ids if fetched.get(int(sid)) is not None
                    and identity in self._stored_row_forms(fetched[int(sid)], **target)), None)
        if (hit is not None or not saved_form or store is not None or not host_uid_recognition_enabled()
                or not self._uid_recognition_enabled() or not _valid_uid(identity_message.get("message_uid"))):
            return hit
        return next((int(sid) for sid in store_ids
                     if self._uid_saved_form_matches(identity_message, fetched.get(int(sid)))), None)

    def _uid_saved_form_matches(self, message, row) -> bool:
        """Check Hermes' text projection of a bound tool result in the current session."""
        content, call_id = message.get("content"), message.get("tool_call_id")
        if (not row or not isinstance(content, str) or message.get("role") != "tool" or row.get("role") != "tool"
                or row.get("session_id") != self._session_id or not call_id or row.get("tool_call_id") != call_id):
            return False
        name = message.get("tool_name") or message.get("name")
        if name and row.get("tool_name") and row["tool_name"] != name:
            return False
        current = _UID_RECOGNITION.get()
        memo = current[2] if current is not None and current[0] == self._uid_recognition_binding() else {}
        key = (int(row["store_id"]), row.get("content"))
        if key not in memo:
            memo[key] = self._uid_saved_forms(row)
        return content in memo[key]

    def _uid_saved_forms(self, row) -> tuple[str, ...]:
        source = row.get("content") or ""
        try:
            if ref := extract_externalized_ref(source):
                if not _is_standalone_externalized_placeholder(source):
                    return ()
                payload = load_externalized_payload(ref, config=self._config, hermes_home=self._hermes_home)
                if payload is None or payload["tool_call_id"] != row.get("tool_call_id") or not isinstance(source := payload.get("content"), str):
                    return ()
                if (is_generated_payload_ref_name(ref)
                        and ref.rsplit("_", 2)[-2] != _content_digest_prefix(source)):
                    return ()
            if _EXTERNALIZED_PLACEHOLDER_PREFIX in source:
                source = self._host_uid_restored({**row, "content": source}, "content")
            if _EXTERNALIZED_PLACEHOLDER_PREFIX not in source and not extract_externalized_ref(source):
                return _hermes_durable_image_text(source)
        except (AttributeError, OSError, TypeError, ValueError, RecursionError):
            pass
        return ()

    def _host_uid_lcm_merge(self, message, uids, bindings, fetched, identity_message=None, *, hermes_home=None) -> Optional[list]:
        """Site 1: one bound row per uid, in order, whose stripped non-empty contents newline-join to this
        assistant's content and whose ordered tool calls match -> [(uid, store_id), ...], else None.
        Compared as the single-row path compares: the dict's #436 identity form against stored rows with
        their ingest placeholders restored. ``_tool_call_uids`` is not stored, so it cannot be compared."""
        source = identity_message if isinstance(identity_message, dict) else message
        content = message.get("role") == "assistant" and source.get("content")
        if len(uids) < 2 or not isinstance(content, str) or not all(uid in bindings for uid in uids):
            return None
        tool_calls = self._stable_tool_calls_identity(source.get("tool_calls"))

        def restored(sid: int, key: str):
            return self._host_uid_restored(fetched.get(sid) or {}, key, hermes_home)

        def walk(pos: int, joined: str, picked: list) -> Optional[list]:
            if pos == len(uids):
                calls = [call for _uid, sid in picked for call in restored(sid, "tool_calls")]
                return picked if joined == content and self._stable_tool_calls_identity(calls) == tool_calls else None
            for sid, _kind in bindings[uids[pos]]:
                part = restored(sid, "content")
                part = part.strip() if isinstance(part, str) else None
                nxt = joined if not part else f"{joined}\n{part}" if joined else part
                if part is not None and content.startswith(nxt) and (
                        found := walk(pos + 1, nxt, picked + [(uids[pos], sid)])):
                    return found
            return None

        return walk(0, "", [])

    def _host_uid_alias_candidates(self, lineage, capture, stored_at, matched, bindings, fetched, aliases, delta):
        """R3-1 (shadow, observational): ``position_proof`` when the rows the nearest bound view neighbours map to
        IN THIS INGEST (stored now, the #436 row, the bound version whose bytes match, else the canonical) are the
        target row's nearest rows bound to a uid of the view (none on a side in both matches; one side bound)."""
        messages, identity = capture["messages"], capture["identity"]
        view = [(idx, message.get("message_uid")) for idx, message in enumerate(messages)
                if _valid_uid(message.get("message_uid"))]
        bindings.update(self._store.host_uid_bindings_for(lineage, {uid for _i, uid in view} - set(bindings)))
        bound_pos = [pos for pos, (_idx, uid) in enumerate(view) if bindings.get(uid)]
        rows = sorted({sid for _i, uid in view for sid, _kind in bindings.get(uid, ())})
        position = {idx: pos for pos, (idx, _uid) in enumerate(view)}
        resolved: dict = {}

        def resolve(pos):
            if pos is None or pos in resolved:
                return resolved.get(pos)
            idx, uid = view[pos]
            if stored_at.get(idx) is not None:
                return int(stored_at[idx])
            if len(matched.get(idx) or ()) == 1:
                return int(matched[idx][0]["store_id"])
            items = bindings[uid]
            hit = self._host_uid_bytes_match([sid for sid, _kind in items], identity[idx], fetched)
            resolved[pos] = hit if hit is not None else next((s for s, kind in items if kind == "canonical"), items[0][0])
            return resolved[pos]

        records = []
        for idx, uid, target in aliases:
            before, after = (resolve(pos) for pos in _around(bound_pos, position[idx]))
            proof = (before, after) == _around(rows, target) and (before is not None or after is not None)
            reason = "position_proof" if proof else "unknown"
            delta[f"replay.unbound.alias_candidate.{reason}"] += 1
            records.append((target, uid, "alias_candidate", reason))
        self._store.add_host_uid_bindings(lineage, records)

    def _host_uid_count(self, delta: Counter, error: Optional[BaseException] = None, *, store=None) -> None:
        delta = +delta
        if error is not None:  # one WARNING per engine, then DEBUG
            logged, self._host_uid_error_logged = getattr(self, "_host_uid_error_logged", False), True
            (logger.debug if logged else logger.warning)("LCM host-uid shadow failed (%s); ingest unaffected",
                                                         type(error).__name__)
        if not delta:
            return
        counts = self._host_uid_counters = getattr(self, "_host_uid_counters", None) or Counter()
        counts.update(delta)
        if getattr(self, "_ingest_read_only", None) is not None:
            return
        durable = {key: value for key, value in delta.items() if key != "skipped.no_uid"}
        if not durable:
            return

        def merged(record):
            record = dict(record) if isinstance(record, dict) else {}
            for key, value in durable.items():
                try:
                    record[key] = int(record.get(key) or 0) + value
                except (TypeError, ValueError, OverflowError):
                    record[key] = value
            return record

        target = {} if store is None else dict(store=store)
        store = self._store if store is None else store
        owned = store._transaction_owner.owns_connection(store._conn)
        try:
            if owned:
                # Same read-modify-write, serialized by the enclosing owner.
                # update_metadata_json must never issue a nested BEGIN here.
                with self._ingest_evidence(**target):
                    value = merged(store.read_metadata_json(HOST_UID_COUNTER_KEY))
                    store._sync_ingest_prelock()
                    store.write_metadata_json([HOST_UID_COUNTER_KEY], json.dumps(value, sort_keys=True))
            elif getattr(store._conn, "in_transaction", False):
                raise sqlite3.OperationalError("host-uid tally skipped: the connection is in a transaction")
            else:
                store.update_metadata_json(HOST_UID_COUNTER_KEY, merged)
        except Exception as exc:
            store._ingest_prelock_write_failed(exc)
            self._raise_ingest_busy(exc, **target)
            counts["errors"] += 1
            logger.debug("LCM host-uid counter write failed (%s)", type(exc).__name__)

    def _host_uid_log_compaction_summary(self) -> None:
        """One INFO line per compaction, counts only; silent on a host that sent no uid."""
        try:
            counts = {k: v for k, v in (getattr(self, "_host_uid_counters", None) or {}).items()
                      if v and k != "skipped.no_uid"}
            if not counts or host_message_uid_mode() == "off":
                return
            agree = sum(v for k, v in counts.items() if _outcome(k) == "agree")
            disagree = sum(v for k, v in counts.items() if _outcome(k) == "disagree")
            logger.info("LCM host-uid shadow: events agree=%d disagree=%d counts=%s", agree, disagree,
                        _fmt_counts(counts))
        except Exception as exc:
            logger.debug("LCM host-uid summary failed (%s)", type(exc).__name__)


def host_uid_doctor_lines(engine: Any) -> list[str]:
    """Doctor ``host_uid`` section: counts only (gate per binding, event counts, errors, table size)."""
    try:
        durable, rows = engine._store.read_metadata_json(HOST_UID_COUNTER_KEY), engine._store.count_host_uid_bindings()
        gate, engine_rows = engine._store.host_uid_gate(), engine._store.count_host_uid_bindings(("engine",))
    except Exception as exc:
        durable, rows, gate = None, f"error: {type(exc).__name__}", []
        engine_rows = rows
    durable = durable if isinstance(durable, dict) else {}
    process = dict(getattr(engine, "_host_uid_counters", None) or {})
    errors = durable.get("errors") if isinstance(durable.get("errors"), int) else 0
    checked, agree = sum(c for c, _a in gate), sum(a for _c, a in gate)
    return [
        f"host_uid_mode: {host_message_uid_mode()}",
        f"host_uid_gate_checked: {checked}",
        f"host_uid_gate_agree: {agree}",
        f"host_uid_gate_disagree: {checked - agree}",
        "host_uid_gate_per_lineage: " + (" ".join(f"{c}/{a}/{c - a}" for c, a in gate[:10]) or "(none)")
        + " (checked/agree/disagree)",
        f"host_uid_event_counts: {_fmt_counts({k: v for k, v in durable.items() if k != 'errors'})}",
        f"host_uid_process_event_counts: {_fmt_counts({k: v for k, v in process.items() if k != 'errors'})}",
        f"host_uid_errors: {errors}" + (f" (process {process['errors']})" if process.get("errors") else ""),
        f"host_uid_bindings_rows: {'absent' if rows is None else rows}",
        f"host_uid_engine_rows: {'absent' if engine_rows is None else engine_rows}",
    ]


_HERMES_SCREENSHOT_MARKER = "[screenshot]"
_HERMES_IMAGE_PART_TYPES = ("image", "image_url", "input_image")


def _hermes_durable_image_text(source: str) -> tuple[str, ...]:
    """The saved text for this image result in current and October Hermes."""
    if not source.startswith(("[", "{")):
        return ()
    try:
        parts = json.loads(source)
    except (ValueError, RecursionError):
        return ()
    envelope = isinstance(parts, dict) and parts.get("_multimodal") is True
    summary = parts.get("text_summary") if envelope else None
    parts = parts.get("content") if envelope else parts
    if not isinstance(parts, list):
        return ()

    text, legacy = [], []
    has_image = False
    for part in parts:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if isinstance(kind, (dict, list)):
            return ()
        if kind in _HERMES_IMAGE_PART_TYPES:
            has_image = True
            if not envelope:
                url = part.get("image_url")
                detail = part.get("detail") or (url.get("detail") if isinstance(url, dict) else None)
                text.append(f"[screenshot detail={detail}]" if detail in ("low", "high", "auto") else _HERMES_SCREENSHOT_MARKER)
                legacy.append(_HERMES_SCREENSHOT_MARKER)
        elif kind == "text" and not summary:
            value = part.get("text", "")
            # JSON storage sorts object keys, so a container's original str() is unprovable.
            if isinstance(value, (dict, list)):
                return ()
            text.append(str(value))
            legacy.append(text[-1])
    if not has_image:
        return ()
    if envelope:
        if summary:
            return () if isinstance(summary, (dict, list)) else (str(summary),)
        return ("\n".join(text) if text else "[multimodal tool result]",)
    return "\n".join(text), "\n".join(legacy)
