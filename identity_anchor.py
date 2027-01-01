"""#436: host-timestamp-anchored, occurrence-bound message identity (design REVISION 1).

Hermes re-issues every durable row on every copy path (compaction generations, rotation, restore,
``replace_messages``) and rewrites, merges and re-orders scaffolding on the way. The message
``timestamp`` survives all of them and LCM stores it as ``observed_at``. Each incoming row with a host
stamp is recognised INDIVIDUALLY against the stored occurrences of the proven lineage instead of as part
of an ordered prefix, so one unmatched row no longer re-appends the rest of the list.

Rules (REVISION 1):
R1 the full replay payload identity plus ``observed_at`` finds CANDIDATES in this session and its
verified compression ancestors (host state.db ``parent_session_id``), consumed once per host
occurrence (multiset); R8 LCM's own carriers and summaries keep their DAG-verified identity.
R5 a NULL stamp is backfilled only for a uniquely proven occurrence, and H1's unstable current-turn
stamp attaches only to the one occurrence proven this turn.
R2 a merge survivor is recognised only by an exact, unique, ordered decomposition into stored
occurrences, or by a relation LCM itself recorded when it saw that composite; R3 a survivor holding
a stored head and a new remainder stores the remainder once (its own stamp unknown) with the relation.
R4 (coverage bound to the summarizer input) lives in compaction's input loop.
R7 carry comes only from the verified compression-ancestor chain, never from a sibling session.
R6 (supersede on positive evidence) hooks the host-rewrite capture.

``LCM_IDENTITY_ANCHOR`` (default on): ``0``/``false``/``no``/``off`` restores the pre-#436 ingest exactly.
"""
from __future__ import annotations

import hashlib
import json
import os
import logging
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import suppress
from difflib import SequenceMatcher
from typing import Any, Dict, Optional

from .host_rewrite import host_rewrite_match

from .recognition_matching import (
    _MAX_DECOMPOSITIONS as _MAX_DECOMPOSITIONS,
    _DECOMPOSE_BUDGET as _DECOMPOSE_BUDGET,
    _DECOMPOSE_MAX_PARTS as _DECOMPOSE_MAX_PARTS,
    _MATCH_WORK_PER_ITEM as _MATCH_WORK_PER_ITEM,
    _MATCH_WORK_FLOOR as _MATCH_WORK_FLOOR,
    _decompositions as _decompositions,
    _match_occurrences as _match_occurrences,
    _reserve_shown as _reserve_shown,
    _reroute_for_null as _reroute_for_null,
)
from .config import identity_anchor_enabled, uid_recognition_enabled
from .fresh_tail import tool_group_safe_end
from .message_analysis import _tool_call_id
from .message_content import canonical_value, host_send_time, normalize_content_value, text_content_for_pattern_matching
from .store import _normalize_observed_at
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

_CARRY_PREFIX = "identity_anchor_carry"
_RECENT_CAP = 16  # rows this process stored lately: the R5 current-turn window
_POOL_WINDOW = 256  # store ids either side of a stamp donor searched for a composite's constituents
_INSERT_DIFF_BUDGET = 1_000_000  # #633: old x new rows compared per insertion diff (quadratic worst case ~40 ms)
_CARRIER_LEDGER_CAP = 256  # #1000: carrier emission keys remembered as seen / retired (process-local)
_PRESENCE_WINDOW_ROWS = 10000  # total stored rows across the presence scope
_PRESENCE_WINDOW_BYTES = 15_000_000  # UTF-8 bytes of stored content and tool-call text across the scope
_PRESENCE_WINDOW_CALL_IDS = 10_000  # stored tool-call entries across the scope (#2466 wait bar)
_PRESENCE_PARSE_BYTES = 256_000  # call-row text parsed as JSON when an id's raw forms differ (#2466 wait bar)
_PRESENCE_WINDOW_LOGGED: set[tuple[str, int, str]] = set()  # store file and session, once per process
_PRESENCE_SHAPE_LOGGED: set[tuple[str, int, str]] = set()  # non-standard tool shapes, once per store and session
_UNREADABLE_CALLS = (object(),)  # an unreadable tool_calls value: no host id can equal it (#2466 review)

_ROTATION_LINEAGE_UNRECORDED: set[tuple[str, str]] = set()  # store file and session whose predecessor write failed, per process


def _ws_equivalent(stored, identity) -> bool:
    return (identity[0] == "user" and bool(identity[1].strip()) and stored != identity
            and stored[1].strip() == identity[1].strip() and tuple(stored[2:]) == tuple(identity[2:]))


_IMAGE_PARTS, _SOUND_PARTS = ("image", "image_url", "input_image"), ("audio", "input_audio")
_FILE_HINT_RE = re.compile(r"\[(?:Image|Audio|Video) attached(?: at)?: [^\n]+\]")
_IMAGE_REF_RE = re.compile(r"""@image:(?:`[^`\n]+`|"[^"\n]+"|'[^'\n]+'|\S+)""")
_VIDEO_LABEL = "[Video frames from "
_MEDIA_MARK_RE = re.compile(r"\[screenshot[\] ]|\[audio omitted|^\[\{")
_DEFAULT_IMAGE_ASK = "What do you see in this image?"


def _host_saved_text(parts) -> str:
    """The text Hermes saves for a user message in parts (its ``_durable_content``): a mark stands for a picture or a sound."""
    lines = []
    for part in parts:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            lines.append(str(part.get("text", "")))
        elif kind in _IMAGE_PARTS:
            url = part.get("image_url")
            detail = part.get("detail") or (url.get("detail") if isinstance(url, dict) else None)
            lines.append(f"[screenshot detail={detail}]" if detail in ("low", "high", "auto") else "[screenshot]")
        elif kind in _SOUND_PARTS:
            lines.append("[audio omitted: not kept in saved history]")
    return "\n".join(lines)


def _lines_at_the_end(text: str, line) -> tuple[list, list]:
    """The lines of ``text`` before the last ones that match ``line`` whole, and these. Line by line: one pattern over the
    whole block would try every way to cut a line that holds many hints."""
    lines = text.removesuffix("\n").split("\n")
    start = len(lines)
    while start and line.fullmatch(lines[start - 1]):
        start -= 1
    return lines[:start], lines[start:]


def _host_file_hints(text: str) -> tuple[Optional[str], list]:
    """What the person wrote and the lines Hermes put behind it, one for each file, after a blank line."""
    words, hints = _lines_at_the_end(text, _FILE_HINT_RE)
    return ("\n".join(words[:-1]), hints) if hints and len(words) > 1 and not words[-1] else (None, [])


def _host_names_every_file(parts) -> bool:
    """Hermes wrote one line with the path or address for each file: its hint for the model, or Hermes Desktop's
    ``@image:<path>``, which can be the first form LCM-X gets. Only then does equal saved text mean the same file: a
    picture from an editor (ACP) or from a terminal chat on a gateway's agent leaves nothing but its mark there. A video is
    one file: its label, then its frames and its sound."""
    files = named = 0
    in_video = False
    for part in parts:
        if part.get("type") != "text":
            files += part.get("type") in _IMAGE_PARTS + _SOUND_PARTS and not in_video
            continue
        text = str(part.get("text", ""))
        in_video = text.startswith(_VIDEO_LABEL)
        files, named = files + in_video, named + len(_host_file_hints(text)[1] or _lines_at_the_end(text, _IMAGE_REF_RE)[1])
    return files == named


def _without_send_time(text: str, timestamp) -> str:
    """A user's text without the send time that Hermes can put in front of it (``gateway.message_timestamps``, #3774)."""
    shown = host_send_time(timestamp) if timestamp is not None and text.startswith("[") else ""
    return text[len(shown):] if shown and text.startswith(shown) else text


def _host_media_shown(stored: str, shown: str, timestamp) -> bool:
    """``shown`` is a saved text of the picture or sound message ``stored``, each with its send time in front or without."""
    return any(_without_send_time(shown, timestamp) in (form, _host_media_cut(form)) for form in _host_media_forms(stored, timestamp))


def _host_media_forms(content: str, timestamp=None) -> list:
    """The other forms in which Hermes hands over the user message stored as ``content``, [] if it holds no picture and no
    sound, or one that no path names. Everybody's: its saved text. Hermes Desktop's: at the end of the turn it writes
    ``@image:<path>`` for each ``[Image attached at: <path>]`` (``_build_persist_user_message``), pictures kept, and saves
    the text of that."""
    if not content.startswith("[{"):
        return []
    try:
        parts = json.loads(content)
    except (ValueError, RecursionError):
        return []
    kinds = [part.get("type") if isinstance(part, dict) else None for part in parts]
    if not all(isinstance(kind, str) for kind in kinds) or not any(kind in _IMAGE_PARTS + _SOUND_PARTS for kind in kinds):
        return []
    if not _host_names_every_file(parts):
        return []
    if timestamp is not None:  # the forms are without the send time
        parts = [{**part, "text": _without_send_time(str(part.get("text", "")), timestamp)} if part.get("type") == "text" else part
                 for part in parts]
    forms = [_host_saved_text(parts)]
    text = str(parts[0].get("text", "")) if kinds[0] == "text" and all(kind in _IMAGE_PARTS for kind in kinds[1:]) else ""
    asked, hints = _host_file_hints(text)
    if hints and all(hint.startswith("[Image attached at: ") for hint in hints):
        refs = "\n".join("@image:" + (path if not re.search(r"""[\s()\[\]{}<>"'`]""", path) else next(
            (f"{quote}{path}{quote}" for quote in "`\"'" if quote not in path), path))
            for path in (hint[len("[Image attached at: "):-1] for hint in hints))
        for typed in (asked, "")[:1 + (asked == _DEFAULT_IMAGE_ASK)]:  # Hermes asks this for a picture sent without a word
            shown = [{"type": "text", "text": f"{typed}\n{refs}" if typed else refs}, *parts[1:]]
            forms += [shown, _host_saved_text(shown)]
    return forms


def _host_media_cut(form):
    """A saved text of a stored picture message as Hermes hands it back: without what a memory had added in its tags (its
    ``sanitize_context``). Only a stored row has this second form: what the host shows is always compared as it is."""
    if not isinstance(form, str) or "memory-context" not in form.lower():
        return form
    try:
        from session_rules.turns import sanitize_context

        cut = sanitize_context(form)
    except Exception:  # no Hermes, or one that does it another way: nothing is known about the cut
        return form
    return cut.strip() or form if isinstance(cut, str) else form


def _host_media_uncut(form, raw: str, joined: bool) -> bool:
    """The texts compared are without what counts as Hermes' task list. Where the heading of one stands in either of them, or
    Hermes says that it joined messages, they must be equal before that cut too, but for one whole list of Hermes behind the
    form: behind a quoted heading everything can count as the list, words of the person too. Hermes ends a list, its notice
    about skills included, with one closing line (``close_todo_snapshot``). It stands behind a text after a blank line, and
    as a part of its own after one line break."""
    from .reconcile import _PRESERVED_TODO_CONTEXT_PREFIX, _TODO_CLOSING_LINE

    form = normalize_content_value(form) or ""
    if not joined and _PRESERVED_TODO_CONTEXT_PREFIX not in form and _PRESERVED_TODO_CONTEXT_PREFIX not in raw:
        return True
    raw, form = raw.strip(), form.strip()
    if not raw.startswith(form) or joined or raw == form:
        return raw == form
    lines = raw[len(form):].split("\n")
    lines = lines[2 if lines[:2] == ["", ""] else 1:] if not lines[0] else []
    return lines[:1] == [_PRESERVED_TODO_CONTEXT_PREFIX] and lines[-1] == _TODO_CLOSING_LINE and (
        lines.count(_PRESERVED_TODO_CONTEXT_PREFIX) == lines.count(_TODO_CLOSING_LINE) == 1)


def _host_media_grown(stored: str, shown: str, timestamp=None) -> bool:
    """``shown`` is the picture or sound message ``stored`` with text parts more at its end: Hermes adds there what a memory
    or a plugin says for this turn (``_append_multimodal_context``). To plain text it adds that in a field LCM never stores.
    In the saved text such a part follows the last mark on the next line. A blank line anywhere behind the mark can mean that
    Hermes joined another message of the person to this one: that is new and gets a row."""
    forms = _host_media_forms(stored, timestamp)
    if not forms:
        return False
    shown = _without_send_time(shown, timestamp)
    if not shown.startswith("[{"):
        return any(isinstance(form, str) and form.endswith("]") and shown.startswith(form + "\n")
                   and shown[len(form) + 1:].strip() and "\n\n" not in shown[len(form):] for form in forms)
    try:
        old, new = json.loads(stored), json.loads(shown)
    except (ValueError, RecursionError):  # its text was cut for the comparison: nothing is known about the rest
        return False
    return len(new) > len(old) and new[:len(old)] == old and all(
        isinstance(part, dict) and part.get("type") == "text" for part in new[len(old):])


_HOST_REWRITE_PRESENCE_ROWS = 10_000


class IdentityAnchorMixin:
    """Mixed into LCMEngine; reads ``self._store``, the reconcile identity helpers and ``_state_db_path``."""

    # -- lineage (R7) --------------------------------------------------------

    def _identity_anchor_chain_cached(self) -> list[str]:
        """Verified ancestors already cached for this binding; never performs I/O."""
        cached = getattr(self, "_identity_anchor_chain_cache", None)
        return cached[1] if cached is not None and cached[0] == str(self._session_id or "") else []

    def _identity_anchor_chain(self, session_id: str | None = None, *, strict: bool = False) -> list[str]:
        """The requested or bound session's verified compression ancestors, nearest first: host state.db
        ``sessions.parent_session_id`` while the parent ended with ``end_reason='compression'``
        (written in one txn by ``publish_compression_child``). Read-only; empty when unreadable,
        or raises when ``strict=True``."""
        session_id = str(self._session_id or "") if session_id is None else session_id
        cached = getattr(self, "_identity_anchor_chain_cache", None)
        if cached is not None and cached[0] == session_id:
            return cached[1]
        chain: list[str] = []
        read = False
        try:
            from .host_uid import _is_fork_child

            path = self._state_db_path()
            if session_id and path.exists():
                conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1.0)
                conn.row_factory = sqlite3.Row
                try:
                    current, seen = session_id, {session_id}
                    for _ in range(256):
                        child = conn.execute("SELECT * FROM sessions WHERE id = ?", (current,)).fetchone()
                        if not child or _is_fork_child(dict(child)):
                            break
                        row = conn.execute(
                            "SELECT id, end_reason FROM sessions WHERE id = ? LIMIT 1",
                            (child["parent_session_id"],),
                        ).fetchone()
                        if not row or str(row[1] or "") != "compression" or str(row[0]) in seen:
                            break
                        current = str(row[0])
                        seen.add(current)
                        chain.append(current)
                    read = True
                finally:
                    conn.close()
        except Exception as exc:  # host DB drift or absence: no ancestry, session scope only
            logger.debug("LCM identity-anchor ancestry read failed: %s", exc)
            if strict:
                raise
            chain = []
        if strict and not read:
            raise sqlite3.OperationalError("identity-anchor ancestry unavailable")
        if read and session_id == self._session_id:  # T4: only a completed read of the binding is cached
            self._identity_anchor_chain_cache = (session_id, chain)
        return chain

    def _identity_anchor_carry_key(self) -> str:
        return f"{_CARRY_PREFIX}:{self._session_id}"

    def _identity_anchor_carry_ranges(self) -> list:
        """Durable anchor carry, revalidated on every load: a source must still be a verified ancestor,
        and only rows above the frontier (not yet covered) stay publishable."""
        if not identity_anchor_enabled() or not self._session_id:
            return []
        try:
            payload = self._store.read_metadata_json(self._identity_anchor_carry_key())
        except Exception:
            return []
        if not isinstance(payload, list) or not payload:
            return []
        chain, frontier = set(self._identity_anchor_chain()), int(self._last_compacted_store_id or 0)
        return [
            (str(source), max(int(start), frontier), int(end))
            for source, start, end in (item for item in payload if isinstance(item, list) and len(item) == 3)
            if str(source) in chain and int(end) > frontier
        ]

    def _register_identity_anchor_carry(self, rows) -> None:
        """R7: publish eligibility for parent rows this session replays: only verified ancestors' rows
        above the frontier, in ranges that never span a row that was not recognised. Durable first."""
        chain, frontier = set(self._identity_anchor_chain()), int(self._last_compacted_store_id or 0)
        wanted: dict[str, set[int]] = defaultdict(set)
        for row in rows:
            owner, store_id = str(row.get("session_id") or ""), int(row["store_id"])
            if owner in chain and store_id > frontier:
                wanted[owner].add(store_id)
        if not wanted:
            return
        current = self._load_compression_carry_ranges()
        added = []
        for owner, ids in wanted.items():
            ids = {i for i in ids if not any(s == owner and a < i <= b for s, a, b in current)}
            if not ids:
                continue
            run = None
            for row in self._store.get_range(owner, start_id=min(ids), end_id=max(ids), limit=100000):
                store_id = int(row["store_id"])
                if store_id in ids:
                    run = (store_id - 1 if run is None else run[0], store_id)
                elif run is not None:
                    added.append((owner, *run))
                    run = None
            if run is not None:
                added.append((owner, *run))
        if added:
            try:
                stored = self._store.read_metadata_json(self._identity_anchor_carry_key())
            except Exception:
                stored = None
            previous = [tuple(item) for item in stored if isinstance(item, list)] if isinstance(stored, list) else []
            merged = self._coalesce_compression_carry_ranges(previous + added)
            self._store.write_metadata_json([self._identity_anchor_carry_key()], json.dumps([list(i) for i in merged]))
            logger.info("LCM identity-anchor carry from verified ancestors: session=%s ranges=%s", self._session_id, added)

    # -- R1-R5 pre-match -----------------------------------------------------

    def _identity_is_lcm_scaffold(self, message, *, verified: bool = False) -> bool:
        """R8: LCM's own summary/carrier rows keep their DAG-verified identity (``verified``: only a
        DAG-verified pure LCM scaffold; else any summary-shaped row, which the anchor leaves alone)."""
        if self._is_verified_replay_scaffold_message(message):
            return True
        text = text_content_for_pattern_matching(message.get("content")) or ""
        return not verified and bool(self._is_context_summary_content(text))

    def _identity_texts(self, row) -> set[str]:
        memo = self._identity_anchor_text_memo
        store_id = int(row.get("store_id") or 0)
        if store_id not in memo:
            forms = (self._stored_row_forms(row) if row.get("observed_at") is not None  # #821: an override form
                     else {self._message_replay_identity(row, stored_row=True)})  # needs a stamp-bound row
            memo[store_id] = {form[1] for form in forms if not _lossy(form)}
        return memo[store_id]

    def _observe_alias_uid_conflicts(self, rows, canonical_stamps, keys_of, occurrences, messages):
        """Count conflicting alias edges; never change matching or persisted state (#1519)."""
        try:
            self._count_alias_uid_conflicts(rows, canonical_stamps, keys_of, occurrences, messages)
        except Exception as exc:
            logger.debug("LCM identity-anchor host UID observation unavailable (%s)", type(exc).__name__)

    def _count_alias_uid_conflicts(self, rows, canonical_stamps, keys_of, occurrences, messages):
        from .config import host_message_uid_mode
        from .host_uid import _valid_uid

        mode = host_message_uid_mode()
        if mode == "off":
            return
        incoming = {idx: messages[idx].get("message_uid") for idx, _key in occurrences
                    if _valid_uid(messages[idx].get("message_uid"))}
        incoming_keys = {key for idx, key in occurrences if idx in incoming}
        row_keys = {id(r): set(keys_of(r)) for r in rows} if incoming_keys else {}
        if canonical_stamps is None:  # discarded provenance cannot justify extra diagnostic reads
            return
        aliases = [r for r in rows
                   if int(r["store_id"]) in canonical_stamps
                   and _normalize_observed_at(canonical_stamps[int(r["store_id"])]) != float(r["observed_at"])
                   and incoming_keys.intersection(row_keys.get(id(r), ()))]
        if not aliases:
            return
        lineage, _problem = self._host_uid_lineage_key()
        if lineage is None:
            return
        if not self._store._host_uid_table_exists():
            return
        # JSON key sets keep these two indexed reads bounded even above SQLite's bind-variable limit.
        canonical = defaultdict(set)
        for sid, uid in self._store._conn.execute(
            "SELECT store_id, uid FROM host_uid_bindings INDEXED BY idx_host_uid_store "
            "WHERE store_id IN (SELECT value FROM json_each(?)) AND lineage_key = ? AND kind = 'canonical'",
            (json.dumps(sorted({int(r["store_id"]) for r in aliases})), lineage),
        ):
            canonical[int(sid)].add(str(uid))
        if not canonical:
            return
        uids = set(incoming.values()) | {uid for values in canonical.values() for uid in values if _valid_uid(uid)}
        engine = {str(uid) for (uid,) in self._store._conn.execute(
            "SELECT uid FROM host_uid_bindings WHERE lineage_key = ? AND kind = 'engine' "
            "AND uid IN (SELECT value FROM json_each(?))", (lineage, json.dumps(sorted(uids))))}
        incoming = {idx: uid for idx, uid in incoming.items() if uid not in engine}
        canonical = {sid: {uid for uid in values if _valid_uid(uid) and uid not in engine}
                     for sid, values in canonical.items()}
        by_key = defaultdict(Counter)
        for idx, key in occurrences:
            if idx in incoming:
                by_key[key][incoming[idx]] += 1
        totals = {key: sum(uids.values()) for key, uids in by_key.items()}
        # Count via the key index without materialising the potentially quadratic edge set.
        count = 0
        for row in aliases:
            known = canonical.get(int(row["store_id"]), ())
            if len(known) == 1:
                uid = next(iter(known))
                count += sum(totals.get(key, 0) - by_key[key][uid] for key in row_keys[id(row)])
        if count:
            logger.debug("LCM identity-anchor host UID shadow would reject alias edges: count=%d", count)

    def _identity_anchor_prematch(self, messages, identity_messages, cursor: int, audit_from: Optional[int] = None,
                                  *, accepted_prefix: int = 0, ledger_pairs=None, ledger_today=None) -> Dict[str, Any]:
        """Rows at or after ``cursor`` recognised as replays of stored occurrences, plus the R3
        remainders to store, the relations to record and the R5 backfills. ``audit_from``: the host
        changed its list before the cursor from there (a positional cursor no longer proves those rows
        stored): a stamped row -- or an unstamped user row (#633) -- there that no stored occurrence
        explains moves ``plan["cursor"]`` back. ``accepted_prefix`` is the compaction boundary
        already verified in this ingest call, even if the cached pre-compaction list differs."""
        accepted_prefix = max(0, min(accepted_prefix, cursor, len(messages)))
        plan: Dict[str, Any] = {"replayed": set(), "remainders": {}, "relations": [], "carry": [], "backfill": [],
                                "cursor": cursor, "accepted_prefix": accepted_prefix}
        self._identity_anchor_text_memo: dict[int, set[str]] = {}
        n = len(messages)
        start = cursor if audit_from is None else max(0, min(audit_from, cursor))
        rewritten = self._identity_anchor_rewritten(messages, cursor)
        if rewritten:  # R6: a rewritten host object is examined like a new row (a merge survivor, ...)
            start = min(start, min(rewritten))
        start = max(start, accepted_prefix)
        ledger_pairs = ledger_pairs or {}
        fetch_start = min(start, ledger_today) if ledger_today is not None else start
        if not identity_anchor_enabled() or not self._session_id or start >= n:
            return plan
        stamps = {}
        for idx in range(n):
            observed_at = _normalize_observed_at(messages[idx].get("timestamp"))
            if observed_at is not None:
                stamps[idx] = observed_at
        wanted = {stamps[idx] for idx in range(fetch_start, n) if idx in stamps}
        from .reconcile import _PRESERVED_TODO_CONTEXT_PREFIX as header, _todo_annotation_span

        snapshots = {i for i in range(start, n) if i not in stamps and messages[i].get("role") == "user"
                     and not messages[i].get("tool_calls") and isinstance(messages[i].get("content"), str)
                     and messages[i]["content"].startswith(header)
                     and _todo_annotation_span(messages[i]["content"], 0) == len(messages[i]["content"])}
        if not wanted and start >= cursor and not snapshots:
            return plan
        # #633: nothing stamped from ``start`` on still leaves a changed prefix to audit (an unstamped row).
        chain = self._identity_anchor_chain()
        rows = self._store.find_rows_by_observed_at(
            str(self._conversation_id or ""), [str(self._session_id), *chain], sorted(wanted)
        ) if wanted else []
        self._load_host_rewrite_overrides(rows)
        plan["stamped_users"] = {int(row["store_id"]) for row in rows if row.get("role") == "user"}
        canonical_stamps = getattr(rows, "canonical_stamps", None)
        consumed = {int(row["store_id"]) for row in ledger_pairs.values()}
        rows = [row for row in rows if int(row["store_id"]) not in consumed]
        by_stamp: dict[float, list] = defaultdict(list)
        for row in rows:
            by_stamp[float(row["observed_at"])].append((row, self._stored_row_forms(row)))
        identities: dict[int, Optional[tuple]] = {}
        recovery_identities = {}
        proof = self._active_emission_proof()
        if proof and any(d.get("kind") == "recovery" for d in proof.get("emissions") or ()):
            projection, projected = self._occurrence_replay_identities(identity_messages, proof)
            recovery_identities = {i: identity for i, (entry, identity) in enumerate(zip(projection.entries, projected))
                                   if entry.kind in {"recovery", "recovery_base"}}
            plan["replayed"].update(i for i, identity in recovery_identities.items() if identity is None)

        def identity_at(idx: int) -> Optional[tuple]:
            if idx not in identities:
                message = identity_messages[idx]
                identity = None if self._identity_is_lcm_scaffold(message) else self._message_replay_identity(
                    message, strip_carrier=False
                )
                identity = recovery_identities.get(idx, identity)
                identities[idx] = None if identity is None or _lossy(identity) else identity
            return identities[idx]

        view_counts: dict = {}

        def view_count(identity) -> int:  # occurrences in the WHOLE host view (multiplicity evidence)
            if not view_counts:
                for i, message in enumerate(identity_messages):
                    key = identities.get(i) if i in identities else self._message_replay_identity(message, strip_carrier=False)
                    view_counts[key] = view_counts.get(key, 0) + 1
            return view_counts.get(identity, 0)

        def shown(idx: int, matched_too: bool = False) -> Counter:  # B-ID-1: the view's own occurrences no
            # stored row has matched yet (matched_too: every other occurrence in the view)
            return Counter((stamps.get(i), identity_at(i)) for i in range(n)  # unstamped: (None, form)
                           if i != idx and (matched_too or i not in matched) and identity_at(i) is not None)

        matched: dict[int, list] = {idx: [row] for idx, row in ledger_pairs.items()}
        emitted = None  # #1000: the view's carriers LCM emitted, still where it emitted them; read once
        carriers = [d for d in (proof.get("emissions") or ()) if isinstance(d, dict) and d.get("kind") == "carrier"
                    ] if proof else []

        def emitted_carrier(idx: int) -> Optional[list]:  # #1000: a carrier LCM emitted around a stored user row
            nonlocal emitted
            if not carriers or identity_messages[idx].get("role") != "user":
                return None
            if emitted is None:
                emitted = self._identity_anchor_emitted_carriers(identity_messages, proof, carriers)
            return self._identity_anchor_emitted_carrier(identity_messages[idx], emitted.get(idx), chain)

        # R1: per key, the host view's occurrences consume the stored ones in order; the rest are new.
        forms_of = {id(r): forms for pairs in by_stamp.values() for r, forms in pairs}
        occurrences = [(idx, (stamps[idx], identity_at(idx))) for idx in sorted(stamps)
                       if idx not in ledger_pairs and stamps[idx] in wanted and identity_at(idx) is not None]
        def keys_of(r):
            return {(float(r["observed_at"]), form) for form in forms_of[id(r)]}
        ws_index = None

        def diag_keys_of(r):
            nonlocal ws_index
            if ws_index is None:  # Only reached after the observer's mode/valid-UID gates.
                from .host_uid import _valid_uid

                ws_index = defaultdict(set)
                for idx, key in occurrences:
                    if not _valid_uid(identity_messages[idx].get("message_uid")):
                        continue
                    ident = key[1]
                    if ident[0] == "user" and ident[1].strip():
                        ws_index[(key[0], ident[1].strip(), tuple(ident[2:]))].add(key)
            keys = keys_of(r)
            if r.get("role") == "user":
                forms = forms_of[id(r)]  # A singleton is necessarily the exact stored identity.
                stored = next(iter(forms)) if len(forms) == 1 else self._message_replay_identity(r, stored_row=True)
                bucket = (float(r["observed_at"]), stored[1].strip(), tuple(stored[2:]))
                keys.update(key for key in ws_index.get(bucket, ()) if _ws_equivalent(stored, key[1]))
            return keys

        self._observe_alias_uid_conflicts(
            rows, canonical_stamps, diag_keys_of, occurrences, identity_messages)
        for store_id, idx in _match_occurrences(rows, keys_of, occurrences).items():
            consumed.add(store_id)
            matched[idx] = [next(r for r, _forms in by_stamp[stamps[idx]] if int(r["store_id"]) == store_id)]
            if idx >= start:
                plan["replayed"].add(idx)
        # #4013: a cut can skip uncovered turns. The absorbed id places the saved media behind the summary.
        # With ids off, only the first row after coverage and its immediate follower can prove the join.
        head = int(messages[0].get("role") == "system")
        if start <= head < n and head not in matched and head not in plan["replayed"]:
            try:
                media = self._identity_anchor_carried_media(messages[head], consumed, matched.get(head + 1))
            except Exception as exc:
                self._raise_ingest_busy(exc)
                logger.warning("LCM joined media: read failed (%s); storing it as before", type(exc).__name__)
                media = None
            if media is not None:
                row, saved_form = media
                plan.setdefault("ws", []).append((row, saved_form))
                self._identity_anchor_take(head, [row], consumed, matched, plan)
        for idx in range(start, n if wanted else start):  # nothing stamped: only the #633 audit below
            if idx in ledger_pairs:
                continue
            identity = identity_at(idx) if idx in stamps and idx not in plan["replayed"] else None
            if identity is not None and identity[0] == "user":
                group = emitted_carrier(idx)  # #1000: Hermes 0.21.5 stamps the adopted carrier with its own clock;
                if group is not None:  # the claim is the descriptor's and the stored text's, never the stamp's
                    self._identity_anchor_take(idx, group, consumed, matched, plan)
                    continue
                row = self._identity_anchor_ws_row(identity, stamps[idx], [r for r, _f in by_stamp[stamps[idx]]], consumed)
                if row is not None:  # R1-ws: the host persisted this occurrence without its edge whitespace
                    plan.setdefault("ws", []).append((row, identity_messages[idx]))
                    self._identity_anchor_take(idx, [row], consumed, matched, plan)
                    continue
                row = self._identity_anchor_media_row(identity, messages[idx], by_stamp[stamps[idx]], consumed)
                if row is not None:  # a picture or sound message in the form Hermes keeps of it
                    plan.setdefault("ws", []).append((row, identity_messages[idx]))
                    self._identity_anchor_take(idx, [row], consumed, matched, plan)
                    continue
                self._capture_merged_user_head(identity_messages[idx], by_stamp[stamps[idx]], consumed)
                self._identity_anchor_user_row(idx, identity, stamps[idx], by_stamp, consumed, matched, plan, view_count,
                                               shown)
            elif idx not in stamps and idx not in plan["replayed"]:  # D-D plan (ii): H1 merged LCM's carrier
                group = self._identity_anchor_carrier_group(identity_messages[idx], consumed)
                group = group if group is not None else emitted_carrier(idx)  # #1000: a survival fit's carrier
                if group is not None:
                    self._identity_anchor_take(idx, group, consumed, matched, plan)
        for idx in sorted(plan["replayed"]):  # a replayed survival-fit projection: its stored replies follow it
            if len(matched.get(idx, ())) == 1 and callable(getattr(self, "_survival_projection_followers", None)):
                for k, row in self._survival_projection_followers(identity_messages, idx, matched[idx][0], stamps):
                    if k in plan["replayed"] or int(row["store_id"]) in consumed:
                        break
                    self._identity_anchor_take(k, [row], consumed, matched, plan)
        for idx in range(cursor, n):  # a cold restart can have no positional prefix to audit
            if idx in ledger_pairs or idx in plan["replayed"] or idx not in stamps or messages[idx].get("role") != "user":
                continue
            copies = [row for row, forms in by_stamp.get(stamps.get(idx - 1), ())
                      if int(row["store_id"]) not in consumed and identity_at(idx) in forms]
            carried = self._identity_anchor_carried_stamp(messages, idx, stamps, copies, matched.get(idx - 1, ()), chain,
                                                          distinct=_distinct_from_predecessor(identity_at, idx))
            carried = self._identity_anchor_durable_stamp(carried, matched.get(idx - 1, ()), stamps.get(idx - 1))
            if carried:
                self._identity_anchor_take(idx, carried, consumed, matched, plan)
            elif any(r["row"] is messages[idx] for r in getattr(self, "_identity_anchor_recoveries", ())):
                # No intermediate ingest: the rewritten recovery may be after the cursor already.
                from .reconcile import _proof_user_identity

                copies = [{"store_id": entry[2]} for entry in getattr(self, "_identity_anchor_recent", ())
                          if entry[0] in [str(self._session_id), *chain] and identity_at(idx) is not None
                          and _proof_user_identity(entry[1]) == _proof_user_identity(identity_at(idx))
                          and entry[2] not in consumed]
                recovery = self._identity_anchor_recovery_stamp(messages, idx, stamps, copies, chain)
                if recovery:
                    plan["relations"].append(("alt_stamp", stamps[idx], recovery, None))
                    self._identity_anchor_take(idx, recovery, consumed, matched, plan)
        if start < cursor:
            self._identity_anchor_audit(messages, identity_messages, cursor, start, stamps, identity_at, consumed, plan,
                                        matched, excluded=ledger_pairs)
        for idx in range(start, n):
            if idx in plan["replayed"] or idx in ledger_pairs or idx in plan["remainders"]:
                continue
            message, candidates = messages[idx], []
            text, stamp = message.get("content"), stamps.get(idx)
            try:
                if (message.get("role") == "assistant" and not message.get("tool_calls") and stamp is not None
                        and isinstance(text, str) and "\n" in text
                        and any(r.get("session_id") == self._session_id and r.get("observed_at") == stamp
                                for r, _f in by_stamp.get(stamp, ()))):
                    # The session/time index predates host stamps (observed_at); keep the bounded read
                    # schema-free. The predecessor subquery also sees unstamped/out-of-scan barriers.
                    candidates = [dict(zip(("store_id", "role", "content", "tool_calls", "observed_at", "previous"), r))
                                  for r in self._store._conn.execute(
                        "SELECT m.store_id, m.role, m.content, m.tool_calls, m.observed_at, "
                        "(SELECT MAX(p.store_id) FROM messages p WHERE p.session_id=m.session_id "
                        "AND p.store_id<m.store_id AND p.role!='user') FROM messages m INDEXED BY idx_msg_session_ts "
                        "WHERE m.session_id=? AND m.observed_at>=? ORDER BY m.observed_at, m.store_id LIMIT 64",
                        (self._session_id, stamp))]
                    for c in candidates:
                        c["consumed"] = c["store_id"] in consumed
                elif idx in snapshots:
                    if not any(messages[i].get("role") == "user" for i in stamps) and not self._store._conn.execute(
                            "SELECT 1 FROM messages WHERE session_id=? AND role='user' "
                            "AND observed_at IS NOT NULL LIMIT 1", (self._session_id,)).fetchone():
                        continue
                    candidates = [dict(zip(("store_id", "role", "content"), r)) for r in self._store._conn.execute(
                        "SELECT store_id, role, content FROM messages INDEXED BY idx_msg_session "
                        "WHERE session_id=? AND role='user' AND substr(content, 1, ?)=? "
                        "ORDER BY store_id DESC LIMIT ?",
                        (self._session_id, len(header), header, _HOST_REWRITE_PRESENCE_ROWS))]
            except Exception:
                logger.warning("LCM host-rewrite candidate read failed; keeping row new")
                continue
            if not candidates:
                continue
            match = host_rewrite_match({**message, "stamp": stamp}, candidates, header=header,
                                      todo_span=len(text) if idx in snapshots else None, prompts_stamped=True)
            if match is not None:
                plan["replayed"].add(idx)
                consumed.update(match.consumed)
                self._note_identity_anchor_version(None, message)
                logger.info("LCM host-rewrite replay: arm=%s parts=%s consumed=%s session=%s",
                            match.arm, match.k, list(match.consumed), self._session_id)
        self._identity_anchor_tool_segments(messages, plan["cursor"], plan["replayed"], matched,
                                            set(plan.get("positional", ())) | plan.get("kept_results", set()))
        for idx in list(plan["remainders"]):
            if idx in plan["replayed"]:
                del plan["remainders"][idx]
        for idx in list(plan.get("joined", ())):
            if idx in plan["replayed"]:
                del plan["joined"][idx]
        plan["explained"] = (plan["replayed"] - plan.get("positional", set())) | ledger_pairs.keys()
        plan["replayed"] = {idx for idx in plan["replayed"] if idx >= plan["cursor"]}
        plan["carry"] = [row for idx in plan["replayed"] | set(plan["remainders"]) for row in matched.get(idx, ())]
        plan["carry"] += [row for row, _message in plan.get("ws", ())]  # R1-ws matches the audit proved too
        if plan["replayed"] and any(str(row.get("session_id")) in chain for row in plan["carry"]):
            # A rotation child resuming onto its ancestors' rows: LCM's own DAG-verified carrier heading
            # the list is compress() output, not a host message (R8).
            for idx in range(plan["cursor"], min(plan["replayed"])):
                if self._identity_is_lcm_scaffold(identity_messages[idx], verified=True):
                    plan["replayed"].add(idx)
        # Seeded run pairs support local carried-stamp proof only: the ledger
        # writer and uid shadow must still see an ordinary unbound prefix.
        plan["matched"] = {idx: rows for idx, rows in {**plan.get("matched", {}), **matched}.items()
                           if idx not in ledger_pairs}
        return plan

    def _identity_anchor_audit(self, messages, identity_messages, cursor, start, stamps, identity_at, consumed, plan,
                               matched, *, excluded=()) -> None:
        """Rows in ``[start, cursor)`` of a list the host changed before the cursor: a stamped host row,
        or an unstamped user row the host inserted there (#633: a /steer row), that
        no stored occurrence explains (key, witness, alias, or a stored copy of its content -- up to
        edge whitespace, with the same stamp or a canonical host-uid binding for a NULL stamp --
        in the tail of this session or a verified ancestor, each copy used once) and no ignore pattern drops was never stored. When there
        is such a row, every other row of the range must be accounted for too (#2071's rule, here for the parent
        list): ``_identity_anchor_unaccounted`` adds the rows provably never stored, and keeps its unsure cases as
        replays. An assistant row the host joined with a message LCM never got is such a row too (#2116,
        ``_identity_anchor_joined_rows``). The cursor moves back to the first row to store; every other row from there stays a replay."""
        from .reconcile import _proof_user_identity

        span = max(64, 2 * (cursor - start))
        held: dict = defaultdict(list)
        chain = self._identity_anchor_chain()
        capped = False  # a session holds more rows than the audited tail: its older copies are not in ``held``
        for session in [str(self._session_id), *chain]:
            tail = self._store.get_session_tail(session, limit=span)
            capped = capped or len(tail) >= span
            for row in tail:
                if int(row["store_id"]) not in consumed:
                    held[_proof_user_identity(self._message_replay_identity(row, stored_row=True))].append(row)
        bindings = None

        def bound_null(idx, row):
            # #1403: content (even unique content) cannot identify a NULL-stamp occurrence.
            # Read only existing canonical host bindings in this verified home/lineage.
            from .host_uid import _valid_uid

            nonlocal bindings
            uid = messages[idx].get("message_uid")
            if not _valid_uid(uid):
                return False
            if bindings is None:
                bindings = {}
                try:
                    lineage, _problem = self._host_uid_lineage_key()
                    if lineage is not None:
                        uids = {m.get("message_uid") for m in messages[start:cursor]
                                if _valid_uid(m.get("message_uid"))}
                        bindings = self._store.host_uid_bindings_for(lineage, uids, ("canonical",))
                except Exception as exc:
                    # Do not let the outer pre-match fallback restore an unproven cursor.
                    logger.warning("LCM audit uid proof unavailable (%s); retaining unproven rows", type(exc).__name__)
            return (int(row["store_id"]), "canonical") in bindings.get(uid, ())

        missed, deferred, audited = [], [], set()
        # #2116/#3927: assistant rows the host joined from several of its rows (stamped plain replies included; rows
        # whose ids do not explain them still fall through to the stamped audit check below).
        merged = [idx for idx in range(start, cursor) if idx not in excluded
                  and messages[idx].get("role") == "assistant" and messages[idx].get("_absorbed_message_uids")
                  and idx not in plan["replayed"] and idx not in plan["remainders"]]
        explained_merged: set[int] = set()
        if merged:
            joined = self._identity_anchor_joined_rows(
                messages, identity_messages, merged, held, explained=explained_merged)
            if joined is None:
                explained_merged.clear()
            plan["unread"] = joined is None
            plan["joined"] = joined or {}
        inserted = None
        for idx in range(start, cursor):
            if idx in excluded:
                continue
            if idx in plan.get("joined", {}):
                missed.append(idx)
                continue
            if idx in explained_merged:
                continue
            identity = identity_at(idx)
            if idx not in stamps:  # #633: an unstamped user row the host inserted (a /steer), not a rewrite
                if identity is None or identity[0] != "user":
                    continue
                if inserted is None:
                    inserted = self._identity_anchor_inserted(messages, start, cursor)
                if idx in inserted:
                    deferred.append(idx)
                continue
            if idx in plan["remainders"]:  # a held head plus a new remainder: the remainder is unstored
                missed.append(idx)
                continue
            if (identity is None or idx in plan["replayed"] or identity[0] not in ("user", "assistant")
                    or identity_messages[idx].get("tool_calls")  # tool rows: the host rewrites them in place
                    or self._message_replay_identity(identity_messages[idx]) != identity  # carries LCM's carrier (R8)
                    or self._matches_ignore_message_patterns(messages[idx])):
                continue
            audited.add(idx)
            copies = [row for row in held.get(_proof_user_identity(identity), ()) if int(row["store_id"]) not in consumed]
            ws = self._identity_anchor_ws_row(identity, stamps[idx], copies, consumed)
            if ws is not None:  # R1-ws: the same occurrence (same stamp, edge whitespace only), recorded
                consumed.add(int(ws["store_id"]))
                plan.setdefault("matched", {})[idx] = [ws]  # host-uid shadow only
                plan.setdefault("ws", []).append((ws, identity_messages[idx]))
                continue
            previous = matched.get(idx - 1, plan.get("matched", {}).get(idx - 1, ()))
            carried = self._identity_anchor_carried_stamp(
                messages, idx, stamps, copies, previous, chain, distinct=_distinct_from_predecessor(identity_at, idx))
            carried = self._identity_anchor_durable_stamp(carried, previous, stamps.get(idx - 1))
            recovery_candidates = copies
            if not copies and any(r["row"] is messages[idx] for r in getattr(self, "_identity_anchor_recoveries", ())):
                # A recovery can drop more orphan followers than the audit tail holds.
                recovery_candidates = [{"store_id": entry[2]} for entry in getattr(self, "_identity_anchor_recent", ())
                                       if entry[0] in [str(self._session_id), *chain] and entry[2] not in consumed
                                       and _proof_user_identity(entry[1]) == _proof_user_identity(identity)]
            # #1328: equal content at a different known stamp is a different occurrence.
            # A NULL copy needs independent occurrence proof before consumption or unique backfill.
            copies = [row for row in copies if row.get("observed_at") == stamps[idx]
                      or row.get("observed_at") is None and bound_null(idx, row)]
            if not copies:
                copies = carried or self._identity_anchor_recovery_stamp(
                    messages, idx, stamps, recovery_candidates, chain)
                if copies and not carried:
                    plan["relations"].append(("alt_stamp", stamps[idx], copies, None))
            if copies:
                consumed.add(int(copies[0]["store_id"]))
                plan.setdefault("matched", {})[idx] = [copies[0]]  # host-uid shadow only
                if (len(copies) == 1 and copies[0].get("observed_at") is None
                        and self._message_replay_identity(copies[0], stored_row=True) == identity):
                    plan["backfill"].append((int(copies[0]["store_id"]), stamps[idx]))
                continue
            missed.append(idx)
        if deferred:  # #633: an inserted row is explained only by a stored copy no other row of the view holds
            reserved = Counter(_proof_user_identity(identity_at(i)) for i in range(cursor)
                               if i not in inserted and i not in plan["replayed"] and i not in audited
                               and identity_at(i) is not None)
            for idx in deferred:
                identity = identity_at(idx)
                if (idx in plan["replayed"] or identity_messages[idx].get("tool_calls")
                        or self._message_replay_identity(identity_messages[idx]) != identity  # carries LCM's carrier (R8)
                        or self._matches_ignore_message_patterns(messages[idx])):
                    continue
                key = _proof_user_identity(identity)
                copies = [row for row in held.get(key, ()) if int(row["store_id"]) not in consumed
                          and (row.get("observed_at") is not None or bound_null(idx, row))]
                if len(copies) > reserved[key]:
                    consumed.add(int(copies[-1]["store_id"]))
                    plan.setdefault("matched", {})[idx] = [copies[-1]]  # host-uid shadow only
                    continue
                missed.append(idx)
        # Topic 9 (T1-479..486): an index the audit has not proven stored is never marked stored. The call-id scan
        # also runs when every audited row is accounted for (route C: a host merge before the cursor), because the
        # audit never examines call and result rows.
        unproven_tools = [idx for idx in range(start, cursor)
                          if idx not in excluded and idx not in audited and idx not in plan["replayed"]
                          and idx not in matched and idx not in plan.get("matched", {})
                          and _trip_key(messages[idx]) is not None]
        if missed or unproven_tools:
            # Class A (#2071 rule): the cursor resumes only behind rows that are accounted for. A position no longer
            # proves a row stored once the host changed the list, and the audit above never examines tool rows.
            # A host object this process stored and now sees rewritten in place (R6) is never credited as present nor
            # made a positional replay here: the version rewind still stores its new version, as on main (#2466 review).
            rewritten = {idx for idx in self._identity_anchor_rewritten(messages, cursor)
                         if idx >= plan.get("accepted_prefix", 0) and idx not in plan["replayed"] and idx not in excluded}
            found = self._identity_anchor_unaccounted(
                messages, identity_messages, cursor, start, identity_at, held, capped, consumed, plan, matched,
                set(excluded) | rewritten, missed)
            tripped = found is None
            if tripped:  # the presence check tripped (logged there): witness the unproven call and result rows
                found = self._identity_anchor_trip_unproven(
                    messages, start, cursor, plan, matched, set(excluded), set(missed), rewritten)
            missed = sorted({*missed, *found})
            if not missed:
                return
            plan["cursor"] = min(missed)
            plan["positional"] = {idx for idx in range(min(missed), cursor) if idx not in missed
                                  and idx not in rewritten and idx not in plan["remainders"]}
            plan["replayed"].update(plan["positional"])
            # A call the audit adds below the cursor splits its segment: its results at or past the old cursor that
            # are already proven stored stay replayed, so restoring the call never stores them again.
            added_ids = {call_id for idx in (*found, *plan.get("joined", ())) for key in (_trip_key(messages[idx]),) if key and key[0] == "call"
                         for call_id in key[1]}
            plan["kept_results"] = {idx for idx in plan["replayed"] if idx >= cursor
                                    for key in (_trip_key(messages[idx]),)  # string ids only, never a raw value
                                    if key and key[0] == "result" and key[1] in added_ids}
            if tripped:  # the presence check tripped (logged there): the same line main logs
                logger.info("LCM identity-anchor: host changed its list before the cursor; %d unstored rows from %d: "
                            "session=%s", len(missed), min(missed), self._session_id)
            else:
                logger.warning("LCM identity-anchor: host changed its list before the cursor; %d row(s) from %d are "
                               "neither stored nor compaction outputs; storing them: session=%s",
                               len(missed), min(missed), self._session_id)

    def _identity_anchor_joined_rows(self, messages, identity_messages, indexes, held, *, explained=None) -> Optional[dict]:
        """#2116: ``{index: (new text or None, its ids)}`` for the assistant rows in ``indexes`` that hold a message LCM never got.

        ``hermes send`` during a turn saves the message as an assistant row of its own. At the next load Hermes joins it
        with the neighbouring reply or call row, texts by one line break in the order of the ids. The ids decide, not the
        text: at least one names a stored row of this lineage, at least one names none, and every call of the row is a call
        of its stored rows. The new text is what remains between the stored texts; if they do not fit (the host cleaned
        one), it is the row's whole text. None stands for the whole row, calls included: the host changed a call (another
        name, other arguments, one more copy) and the stored rows do not hold it. Main's result (a replay by position) stays for a row that is stored whole, one
        with an id of ours, one whose stored row was deleted, and a new text equal to a stored row without any id.
        None on a failed read: main's result too, and the next ingest audits the range again (#1353)."""
        from .config import host_message_uid_mode
        from .host_uid import _joined_new_text, _valid_uid

        out, ids_of, local_explained = {}, {}, set()
        for idx in indexes:
            uid, absorbed = messages[idx].get("message_uid"), messages[idx]["_absorbed_message_uids"]
            if isinstance(absorbed, (list, tuple)) and all(_valid_uid(part) for part in (uid, *absorbed)):
                ids_of[idx] = list(dict.fromkeys([uid, *absorbed]))
        if not ids_of or host_message_uid_mode() == "off":
            return out
        try:
            lineage, problem = self._host_uid_lineage_key()
            if lineage is None:
                return None if problem == "read_error" else out
            bound = self._store.host_uid_bindings_for(
                lineage, {uid for ids in ids_of.values() for uid in ids},
                ("canonical", "version", "alias_candidate", "engine"))
            ours = self.__dict__.get("_engine_uids_pending", {}).keys() | {
                uid for uid, items in bound.items() if any(kind == "engine" for _sid, kind in items)}
            rows: dict = {}
            self._host_uid_fetch({sid for uid, items in bound.items() if uid not in ours for sid, _kind in items}, rows)
            named = self._store.host_uid_uids_of_stores(lineage, [row["store_id"] for group in held.values() for row in group])
            unnamed = {key[1].strip() for key, group in held.items() if key[0] == "assistant"
                       and any(int(row["store_id"]) not in named for row in group)} - {""}
            for idx, ids in ids_of.items():
                message, new = identity_messages[idx], [uid for uid in ids if uid not in bound]
                content, calls = message.get("content"), message.get("tool_calls") or []
                parts = [[rows[sid] for sid, _kind in bound.get(uid, ()) if rows.get(sid)] for uid in ids]
                if (not ours.isdisjoint(ids) or not isinstance(content, str) or not isinstance(calls, list)
                        or any(not part for uid, part in zip(ids, parts) if uid in bound)
                        or self._identity_is_lcm_scaffold(message, verified=True)
                        or self._matches_ignore_message_patterns(messages[idx])):
                    continue
                if not new:
                    if explained is not None and self._host_uid_joined_match(message, parts) is not None:
                        local_explained.add(idx)
                    continue
                if len(new) == len(ids):
                    continue
                stored_calls = {_tool_call_id(call) for part in parts for row in part for call in row.get("tool_calls") or ()}
                if not {_tool_call_id(call) for call in calls} <= stored_calls:
                    continue
                if not self._host_uid_calls_stored(calls, {row["store_id"]: row for part in parts for row in part}.values()):
                    if explained is not None:
                        local_explained.add(idx)
                    out[idx] = (None, new)
                    continue
                texts = self._host_uid_part_texts(parts)
                content = content.strip()
                if any(content in part for part in texts if part):
                    if explained is not None:
                        local_explained.add(idx)
                    continue
                text = _joined_new_text(content, texts)
                if not text:
                    if explained is not None:
                        local_explained.add(idx)
                    continue
                if text in unnamed:
                    continue
                if explained is not None:
                    local_explained.add(idx)
                if not self._matches_ignore_message_patterns({"role": "assistant", "content": text}):
                    out[idx] = (text, new)
        except Exception as exc:
            self._raise_ingest_busy(exc)
            logger.warning("LCM joined-row ids unavailable (%s); keeping positional replays", type(exc).__name__)
            return None
        if explained is not None:
            explained.update(local_explained)
        return out

    def _identity_anchor_trip_unproven(self, messages, start, cursor, plan, matched, excluded, missed,
                                       rewritten) -> list[int]:
        """Topic 9: on a tripped presence window, the unproven call and result rows in ``[start, cursor)`` that
        this session's previous completed ingest never held (F8: the witness frozen when it finished, F3: as
        immutable keys; ignored rows are never witnesses, F4). A witnessed row keeps today's credit; one witness key
        credits one view row. An id that is ambiguous in the view or the witness keeps main's result (F6). A result
        joins only with its call: added now, fresh at or past the cursor, in the accepted prefix before ``start``
        and held by the witness, or a non-ignored view row that is proven or witnessed (F1). A result id repeated in
        the view is ambiguous too. A result whose call is ignored or absent keeps main's result (no orphan; tool pairs, I8)."""
        witness = Counter(getattr(self, "_trip_witness_for_audit", None) or ())
        witness_all = Counter(witness)
        keys = {idx: _trip_key(message) for idx, message in enumerate(messages)}
        call_ids = Counter(call_id for key in keys.values() if key and key[0] == "call" for call_id in key[1])
        witness_ids = Counter()
        for key, count in witness.items():
            for call_id in (key[1] if key[0] == "call" else ()):
                witness_ids[call_id] += count
        result_ids = Counter(key[1] for key in keys.values() if key and key[0] == "result")
        ambiguous = {call_id for call_id, count in call_ids.items() if count > 1}
        ambiguous |= {call_id for call_id, count in witness_ids.items() if count > 1}
        ambiguous |= {call_id for call_id, count in result_ids.items() if count > 1}  # repeated result ids

        def ignored(idx):
            try:
                return bool(self._matches_ignore_message_patterns(messages[idx]))
            except Exception:
                return True

        def proven(idx):
            return (idx in matched or idx in plan.get("matched", {}) or idx in plan["replayed"]
                    or idx in excluded or idx in missed or idx in plan["remainders"] or idx in rewritten)

        added, witnessed, results = [], set(), []
        for idx in range(start, cursor):
            key = keys.get(idx)
            if key is None or proven(idx) or ignored(idx):
                continue
            ids = key[1] if key[0] == "call" else (key[1],)
            if any(call_id in ambiguous for call_id in ids):
                continue
            if witness[key] > 0:
                witness[key] -= 1
                witnessed.add(idx)
            elif key[0] == "call":
                added.append(idx)
            else:
                results.append(idx)
        call_at = {call_id: idx for idx, key in keys.items() if key and key[0] == "call" for call_id in key[1]}
        added_calls = set(added)
        for idx in results:
            call = call_at.get(keys[idx][1])
            if call is None or ignored(call):
                continue  # an absent or ignored call: main's result, never an orphan result
            # Its call is stored or written now: added here, fresh at or past the cursor, in the accepted prefix
            # before ``start``, or a proven or witnessed view row (F1).
            prefix_call = call < start and witness_all[keys[call]] > 0  # held by the previous ingest's list
            if call in added_calls or call >= cursor or prefix_call or call in witnessed or proven(call):
                added.append(idx)
        return sorted(added)

    def _identity_anchor_unaccounted(self, messages, identity_messages, cursor, start, identity_at, held, capped,
                                     consumed, plan, matched, excluded, missed) -> Optional[list[int]]:
        """Call and result rows in ``[start, cursor)`` that are neither bound, matched, a compaction output (LCM's
        own scaffold) nor ignored, and whose id is stored nowhere in the scope: this session, its verified ancestors
        and its recorded predecessors, within the row and stored-byte budgets. One id is one invocation, so an id
        stored anywhere accounts for its rows, including an upgraded store's pre-ledger rows. Pairs stay whole and a
        reused id keeps main's result. Text rows are not checked (#2116, v0.30.x). ``capped``, ``held`` and
        ``consumed`` are retained for callers but unused. Past the window, on a non-standard stored tool shape, or on a
        failed read, it returns None (a trip): the caller then keeps main's plan exactly, adding nothing beyond its own finds,
        as on main. Unsure is accounted (the positional replay, as before): a call row whose ids cannot be read.
        With no candidates or eligible rewrites, skip reads because a trip gives the same caller plan (#2293)."""
        calls_memo: dict = {}  # view rows are read several times below

        def calls(msg, stored=False):
            if not stored:
                if id(msg) not in calls_memo:
                    calls_memo[id(msg)] = read_calls(msg, False)
                return calls_memo[id(msg)]
            return read_calls(msg, True)

        def read_calls(msg, stored):
            value = msg.get("tool_calls") or ()
            if isinstance(value, str):
                try:
                    value = canonical_value(json.loads(value))
                except ValueError:
                    return _UNREADABLE_CALLS  # unreadable: equal to nothing, so never proof of a copy
            if not stored and isinstance(value, list) and any(
                    not isinstance(c.get("id"), str) for c in value if isinstance(c, dict)):
                return None  # non-string host ids cannot prove absence against SQLite's JSON casts
            return tuple(sorted(str(c.get("id") or "") for c in value if isinstance(c, dict))) if isinstance(
                value, list) else ()

        def tool_row(msg):
            return calls(msg) != () or msg.get("role") == "tool" and bool(msg.get("tool_call_id"))

        def key(msg, stored=False):
            ids = calls(msg, stored=stored)
            if ids is None or ids is _UNREADABLE_CALLS:
                return None
            if ids:
                return ("call", ids)
            if msg.get("role") == "tool" and msg.get("tool_call_id"):
                return ("tool", str(msg["tool_call_id"])) if stored or isinstance(msg["tool_call_id"], str) else None
            identity = self._message_replay_identity(msg, stored_row=stored)
            return None if _lossy(identity) else (identity[0], identity[1].strip())

        explained = set(excluded) | set(matched) | set(plan.get("matched", {})) | plan["replayed"] | set(missed)
        try:
            # Only call and result rows are presence-checked (class A). A replaced reply (#2116) keeps main's
            # result: its text identity can load payload files the window cannot bound (#2466 review, split to
            # v0.30.x under #2467).
            candidates = {idx: key(identity_messages[idx]) for idx in range(start, cursor)
                          if idx not in explained and tool_row(identity_messages[idx])
                          and not (self._identity_is_lcm_scaffold(identity_messages[idx])
                                   and identity_at(idx) is None)  # scaffold first: identity_at parses arguments
                          and not self._matches_ignore_message_patterns(messages[idx])}
            if not candidates and not any(idx >= plan.get("accepted_prefix", 0) and idx not in plan["replayed"]
                                          for idx in self._identity_anchor_rewritten(messages, cursor)):
                return []
            session = str(self._session_id)
            chain = self._identity_anchor_chain()
            cached = getattr(self, "_identity_anchor_chain_cache", None)
            if self._state_db_path().exists() and (cached is None or cached[0] != session):
                raise ValueError("incomplete ancestry read")
            predecessors = self._rotation_predecessor_session_ids(session)
            # The helper swallows read errors. Verify its reads before trusting the scope as complete.
            for hop, source in enumerate([session, *predecessors]):
                value = self._store.read_metadata_json(self._rotation_predecessor_metadata_key(source))
                next_source = value if isinstance(value, str) and value and value not in [session, *predecessors[:hop]] else None
                if next_source != (predecessors[hop] if hop < len(predecessors) else None):
                    raise ValueError("incomplete rotation predecessor scope")
            scope = list(dict.fromkeys([session, *chain, *predecessors]))
            failed = {session_id for path, session_id in _ROTATION_LINEAGE_UNRECORDED
                      if path == os.path.realpath(str(self._db_path))}
            if set(scope) & (getattr(self, "_rotation_lineage_unrecorded", set()) | failed):
                # Any session of the scope whose own predecessor write failed ends the scope early (#2466 review).
                raise ValueError("unrecorded rotation lineage")
            rows = {int(row["store_id"]): row for group in held.values() for row in group}
            budget, byte_budget, id_budget = _PRESENCE_WINDOW_ROWS, _PRESENCE_WINDOW_BYTES, _PRESENCE_WINDOW_CALL_IDS
            for source in scope:
                # Size the window in SQL before loading any row (#2466 review, wait bar): stored UTF-8 bytes per row
                # (SQLite's length() of text stops at the first NUL, and Python loads the whole value), newest first,
                # stopping at the first budget it passes, so an over-budget scope costs at most its budget plus one
                # row of reading and decodes nothing. Only call and result rows are compared, by their stored text,
                # so the audit loads no payload file. Stored tool-call entries are counted too: the audit's work grows
                # with them, so a window of wide parallel call rows is bounded as well. Only the standard tool shape is
                # admitted (#2466 review, scope cut): tool_calls NULL, or a JSON array of objects whose id and
                # function.arguments are text. Any other row gives main's result for the whole audit, before any row
                # loads, so SQL-visible limits bound the work on the admitted path. A row with more entries than the
                # whole call-id window returns its length before any entry is checked, so the loop below trips on it
                # and admission checks at most about two windows of entries in all.
                sized = self._store._conn.execute(
                    "SELECT length(CAST(content AS BLOB)), length(CAST(tool_calls AS BLOB)), "
                    "CASE WHEN tool_calls IS NULL THEN 0 WHEN length(CAST(tool_calls AS BLOB)) > ? THEN -1 "
                    "WHEN NOT json_valid(tool_calls) THEN -1 "
                    "WHEN json_type(tool_calls) <> 'array' THEN -1 "
                    "WHEN json_array_length(tool_calls) > ? THEN json_array_length(tool_calls) "
                    "WHEN EXISTS (SELECT 1 FROM json_each(tool_calls) AS e WHERE e.type <> 'object' "
                    "OR json_type(e.value, '$.id') IS NOT 'text' "
                    "OR json_type(e.value, '$.function.arguments') IS NOT 'text') THEN -1 "
                    "ELSE json_array_length(tool_calls) END "
                    "FROM messages WHERE session_id=? ORDER BY store_id DESC LIMIT ?",
                    (_PRESENCE_WINDOW_BYTES, _PRESENCE_WINDOW_CALL_IDS, source, budget + 1))
                count, shape_ok = 0, True
                for content_len, calls_len, call_ids in sized:
                    count += 1
                    if call_ids < 0:
                        shape_ok = False
                        break
                    byte_budget -= (content_len or 0) + (calls_len or 0)
                    id_budget -= call_ids
                    if count > budget or byte_budget < 0 or id_budget < 0:
                        break
                sized.close()
                if not shape_ok:
                    notice = (str(self._db_path), self._db_path.stat().st_ino, session)
                    if notice not in _PRESENCE_SHAPE_LOGGED:
                        logger.info("LCM identity-anchor presence check skipped: non-standard tool-call shape: "
                                    "session=%s scope=%d", session, len(scope))
                        _PRESENCE_SHAPE_LOGGED.add(notice)
                    return None  # a trip: the caller restores main's plan
                if count > budget or byte_budget < 0 or id_budget < 0:
                    notice = (str(self._db_path), self._db_path.stat().st_ino, session)
                    if notice not in _PRESENCE_WINDOW_LOGGED:
                        logger.info("LCM identity-anchor presence window incomplete: session=%s scope=%d "
                                    "budget=%d bytes=%d call_ids=%d", session, len(scope), budget, byte_budget, id_budget)
                        _PRESENCE_WINDOW_LOGGED.add(notice)
                    return None  # a trip: the caller restores main's plan
                end, pages = None, []
                while True:
                    limit = min(256, budget + 1)
                    tail = (self._store.get_session_tail(source, limit=limit) if end is None else
                            self._store.get_session_rows_through(source, end, limit))
                    budget -= len(tail)
                    pages.append(tail)
                    if len(tail) < limit:
                        break
                    end = int(tail[0]["store_id"]) - 1
                for page in reversed(pages):  # Preserve the previous chronological copy-consumption order.
                    rows.update((int(row["store_id"]), row) for row in page)
            # One id, one invocation (#2466 review, plain rule). Every call id and result id stored anywhere in the
            # scope counts as stored. An id whose call rows differ between the view and the window (the row's ids,
            # tool names, or arguments compared as parsed JSON) is reused: its rows keep main's result (#2172).
            # Result text is not compared: the store can hold one result in another form (an externalized or a
            # host-pruned output).
            call_sig: dict = defaultdict(set)
            rows_by_id: dict = defaultdict(list)
            form_token: dict = {}
            stored_calls, stored_results = set(), set()

            def canonical(arguments):
                if isinstance(arguments, str):
                    try:
                        arguments = canonical_value(json.loads(arguments))
                    except ValueError:
                        return arguments.strip()
                return json.dumps(arguments, sort_keys=True, separators=(",", ":"), default=str)

            def shape(msg, parse=False):
                value = msg.get("tool_calls") or ()
                if isinstance(value, str):
                    with suppress(ValueError, TypeError):
                        value = canonical_value(json.loads(value))
                parts = []
                for c in value if isinstance(value, list) else ():
                    function = (c.get("function") or {}) if isinstance(c, dict) else {}
                    if isinstance(c, dict) and isinstance(function, dict):
                        arguments = function.get("arguments")
                        if parse:
                            arguments = canonical(arguments)
                        elif not isinstance(arguments, str):
                            arguments = object()  # equal to nothing as stored: parsed within the budget
                        parts.append((str(c.get("id") or ""), str(function.get("name") or ""), arguments))
                return tuple(sorted(parts))

            def note(msg, stored):
                ids = calls(msg, stored=stored)
                if ids:
                    if ids is _UNREADABLE_CALLS:
                        return
                    # One lookup per row: a row with many ids would otherwise rehash its whole form per id.
                    form = form_token.setdefault(shape(msg), len(form_token))
                    for call_id in ids:
                        call_sig[call_id].add(form)
                        rows_by_id[call_id].append(msg)
                        if stored:
                            stored_calls.add(call_id)
                elif stored and msg.get("role") == "tool" and msg.get("tool_call_id"):
                    stored_results.add(str(msg["tool_call_id"]))

            for store_id in sorted(rows):
                note(rows[store_id], True)
            for msg in identity_messages:
                note(msg, False)
            # Raw forms first; arguments are parsed only for an id whose raw forms differ, within a byte budget (the
            # wait bar). Past it the id stays reused, which is main's result.
            reused, parse_budget, parsed, parsed_token = set(), _PRESENCE_PARSE_BYTES, {}, {}

            def parsed_shapes(group):
                nonlocal parse_budget
                pending = [m for m in group if id(m) not in parsed]
                if pending:
                    need = sum(len(repr(m.get("tool_calls"))) for m in pending) if parse_budget > 0 else 1
                    if need > parse_budget:
                        parse_budget = 0  # spent: every later differing id stays reused
                        return False
                    parse_budget -= need
                    for m in pending:
                        parsed[id(m)] = parsed_token.setdefault(shape(m, parse=True), len(parsed_token))
                return True

            for call_id, forms in call_sig.items():
                if len(forms) > 1:
                    group = rows_by_id[call_id]
                    if not parsed_shapes(group) or len({parsed[id(m)] for m in group}) > 1:
                        reused.add(call_id)
        except Exception as exc:
            logger.warning("LCM identity-anchor presence unavailable (%s); keeping positional replays", type(exc).__name__)
            return None  # a trip: the caller restores main's plan
        results_of: dict = defaultdict(list)
        callers: dict = defaultdict(list)
        for k, msg in enumerate(identity_messages):
            ids = calls(msg) or ()
            if ids:
                for call_id in ids:
                    callers[call_id].append(k)
            elif msg.get("role") == "tool" and msg.get("tool_call_id"):
                results_of[str(msg["tool_call_id"])].append(k)
        # A view that shows one id on more than one call row, or more than one result, is a reused id too.
        reused |= {call_id for rows_of in (callers, results_of) for call_id, at in rows_of.items() if len(at) > 1}
        # A tool segment (a call row and the results right after it) is replayed whole or not at all
        # (_identity_anchor_tool_segments): storing one of its rows makes its stored rows at or past the cursor
        # stored again. So no row of a segment that holds such a stored row is stored here (#2466 review).
        blocked, k = set(), 0
        while k < len(identity_messages):
            if identity_messages[k].get("role") == "assistant" and identity_messages[k].get("tool_calls"):
                end = k + 1
                while end < len(identity_messages) and identity_messages[end].get("role") == "tool":
                    end += 1
                if any(j >= cursor and (set(calls(identity_messages[j]) or _UNREADABLE_CALLS) <= stored_calls if j == k else
                                        str(identity_messages[j].get("tool_call_id") or "") in stored_results)
                       for j in range(k, end)):
                    blocked.update(range(k, end))
                k = end
            else:
                k += 1
        from .config import host_message_uid_mode
        from .host_uid import _valid_uid

        new, distinct_reused, bound_newer_calls = set(), set(), set()
        needs_uid_check = {}
        for idx, wanted in candidates.items():
            if wanted is None:
                continue  # unsure: accounted, as on main
            ids = set(wanted[1]) if wanted[0] == "call" else {wanted[1]}
            if idx in blocked:
                continue
            if not (ids & reused or ids & (stored_calls if wanted[0] == "call" else stored_results)):
                new.add(idx)
                continue
            if any(len(callers.get(cid, ())) > 1 or len(results_of.get(cid, ())) > 1 for cid in ids):
                continue  # repeated inside the live view itself: keep main's result
            uid = messages[idx].get("message_uid")
            if _valid_uid(uid) and not messages[idx].get("_absorbed_message_uids"):
                needs_uid_check[idx] = (wanted, ids, uid)
        if needs_uid_check and host_message_uid_mode() != "off":
            try:
                lineage, _problem = (
                    self._host_uid_lineage_key() if self._store._host_uid_table_exists() else (None, None)
                )
                if lineage is not None:
                    def plain_uid(msg):
                        u = msg.get("message_uid")
                        return u if _valid_uid(u) and not msg.get("_absorbed_message_uids") else None

                    binding_kinds = ("canonical", "version", "alias_candidate", "constituent", "engine")
                    bound = self._store.host_uid_bindings_for(
                        lineage, {uid for _, _, uid in needs_uid_check.values()}, binding_kinds
                    )
                    unbound = {idx: v for idx, v in needs_uid_check.items() if v[2] not in bound}
                    first_canonical = None
                    if unbound:
                        # Stop at the first 500-row batch holding an earlier canonical binding.
                        # Keeps kind == "canonical" (not stored_new-only) so upgraded sessions
                        # whose first row has anchor_replay continue to work under #3965.
                        batch = []
                        limit_idx = max(unbound)
                        for j in range(limit_idx + 1):
                            if j < limit_idx:
                                u = plain_uid(messages[j])
                                if u is not None:
                                    batch.append((j, u))
                            if batch and (len(batch) >= 500 or j == limit_idx):
                                prior_bound = self._store.host_uid_bindings_for(
                                    lineage, {u for _, u in batch}, ("canonical",)
                                )
                                first_canonical = next(
                                    (pj for pj, pu in batch
                                     if any(kind == "canonical" for _, kind in prior_bound.get(pu, ()))),
                                    None,
                                )
                                if first_canonical is not None:
                                    break
                                batch.clear()
                    eligible = {
                        idx: v for idx, v in unbound.items()
                        if first_canonical is not None and first_canonical < idx
                    }
                    if eligible:
                        stored_by_role: dict = {"call": defaultdict(set), "tool": defaultdict(set)}
                        for sid, srow in rows.items():
                            s_ids = calls(srow, stored=True)
                            if s_ids and s_ids is not _UNREADABLE_CALLS:
                                for cid in s_ids:
                                    stored_by_role["call"][cid].add(int(sid))
                            elif srow.get("role") == "tool" and srow.get("tool_call_id"):
                                stored_by_role["tool"][str(srow["tool_call_id"])].add(int(sid))
                        check_sids = sorted({
                            sid for wanted, ids, _uid in eligible.values()
                            for cid in ids for sid in stored_by_role[wanted[0]].get(cid, ())
                        } | {
                            sid for wanted, _ids, _uid in eligible.values()
                            if wanted[0] == "tool"
                            for sid in stored_by_role["call"].get(wanted[1], ())
                        })
                        canonical_uids: dict[int, set[str]] = defaultdict(set)
                        tainted_sids: set[int] = set()
                        for pos in range(0, len(check_sids), 500):
                            chunk = check_sids[pos:pos + 500]
                            for sid, stored_uid, kind, proof_kind, disagree in self._store._conn.execute(
                                f"SELECT store_id, uid, kind, proof_kind, disagree_seen "
                                f"FROM host_uid_bindings INDEXED BY idx_host_uid_store "
                                f"WHERE store_id IN ({','.join('?' * len(chunk))}) AND lineage_key = ?",
                                [*chunk, lineage],
                            ):
                                sid = int(sid)
                                if kind == "canonical" and proof_kind == "stored_new" and not disagree:
                                    canonical_uids[sid].add(str(stored_uid))
                                else:
                                    tainted_sids.add(sid)
                        for idx, (wanted, ids, uid) in eligible.items():
                            sids = {sid for cid in ids for sid in stored_by_role[wanted[0]].get(cid, ())}
                            if (sids or wanted[0] == "tool") and all(
                                sid not in tainted_sids and canonical_uids.get(sid) and uid not in canonical_uids[sid]
                                for sid in sids
                            ):
                                # #3965: every stored row for this id/role has only clean canonical stored_new
                                # binding(s) for different uid(s), this host message_uid is unbound, and an
                                # earlier row in the list already carries a canonical binding.
                                new.add(idx)
                                distinct_reused.add(idx)
                                if wanted[0] == "tool":
                                    call_id = wanted[1]
                                    latest_result_sid = max(stored_by_role["tool"].get(call_id, ()), default=-1)
                                    if any(
                                        sid > latest_result_sid
                                        and sid not in tainted_sids
                                        and any(
                                            (u := plain_uid(messages[k])) is not None
                                            and u in canonical_uids.get(sid, set())
                                            and parsed_shapes((identity_messages[k], rows[sid]))
                                            and parsed[id(identity_messages[k])] == parsed[id(rows[sid])]
                                            for k in callers.get(call_id, ())
                                        )
                                        for sid in stored_by_role["call"].get(call_id, ())
                                    ):
                                        bound_newer_calls.add(call_id)
            except Exception as exc:
                self._raise_ingest_busy(exc)
                logger.warning("LCM identity-anchor reused-id uid check unavailable (%s); keeping main's plan",
                               type(exc).__name__)

        # Groups stay whole (#2466 review). A new call is stored only if each result of its ids in the view is stored
        # now, or sits at or past the cursor and is not replayed (the view's own later rows). A new result is stored
        # only if its call is stored, or a call row carrying its id is stored now and not dropped by the ignore
        # patterns. Anything else keeps main's result, never a split pair.
        stored_now = set(missed) | new
        ignored: dict = {}

        def dropped(k):
            if k not in ignored:
                ignored[k] = self._matches_ignore_message_patterns(messages[k])
            return ignored[k]

        changed = True
        while changed:
            changed = False
            for idx in sorted(new):
                wanted = candidates[idx]
                reused_distinct = idx in distinct_reused
                if wanted[0] == "call":
                    ok = all(j in stored_now
                             or (not reused_distinct and j < cursor and call_id in stored_results)
                             or (j >= cursor and j not in plan["replayed"]
                                 and call_id not in stored_results and not dropped(j))
                             for call_id in wanted[1] for j in results_of.get(call_id, ()))
                else:
                    ok = ((not reused_distinct and wanted[1] in stored_calls)
                          or (reused_distinct and wanted[1] in bound_newer_calls)
                          or any(k in stored_now and not dropped(k) for k in callers.get(wanted[1], ())))
                if not ok:
                    new.discard(idx)
                    distinct_reused.discard(idx)
                    stored_now.discard(idx)
                    changed = True
        return sorted(new)

    def _identity_anchor_record_recovery(self, result, emissions, messages=()) -> None:
        """#1505: keep the actual published recovery object, never a displaced-occurrence mapping."""
        entries = [d for d in emissions if d.get("kind") == "recovery"]
        if len(entries) != 1:
            return
        idx = entries[0]["output_occurrence"]["index"]
        row = result[idx]
        receipt = {"row": row, "content": row["content"], "index": idx,
                   "session": str(self._session_id), "keys": self._identity_anchor_occurrence_keys(row),
                   "store": self._store, "home": str(self._hermes_home), "conversation": str(self._conversation_id),
                   "generation": getattr(self, "_identity_anchor_user_generation", 0), "stamp": None, "used": False,
                   "max_store_id": self._store.max_store_id()}  # the recovered turn was stored before its recovery
        # Bind the note to the latest input user occurrence, never to a later equal-text row.
        source = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        receipt["source_stamp"] = _normalize_observed_at(source.get("timestamp")) if source is not None else None
        receipts = list(getattr(self, "_identity_anchor_recoveries", ()))
        for previous in receipts:
            if (previous["row"] is row or previous["store"] is self._store
                    and previous["generation"] == receipt["generation"]):
                previous["blocked"] = receipt["blocked"] = True
        self._identity_anchor_recoveries = (receipts + [receipt])[-4:]
        self._identity_anchor_recovery = receipt

    def _identity_anchor_link_durable_recovery(self, attempt, lineage) -> bool | None:
        """#1523: durable doubt is a visible link, never authority to skip a cold user row."""
        from . import ingest_ledger
        from .store import _normalize_conversation_id_value

        conn, salt = self._store._conn, attempt["salt"]
        view, _reason = ingest_ledger.emission_candidate(conn, lineage)
        if view is None:
            return
        emitted = ingest_ledger.decode_entries(view["entries"])
        entries = attempt["entries"]
        recoveries = list(conn.execute(
            "SELECT emission_id,output_index,descriptor_digest,observed_stamp,recovered_store_id "
            "FROM ledger_emissions WHERE lineage=? AND view_seq=? AND kind='recovery' "
            "AND recovered_store_id IS NOT NULL AND state IN ('proposed','adopted')",
            (lineage, view["view_seq"])))
        if len(recoveries) != 1:
            return
        emission, idx, digest, observed, target = recoveries[0]
        if (idx != len(emitted) - 1 or idx >= len(entries)
                or any(a.identity_digest != b.identity_digest or a.stamp_digest != b.stamp_digest
                       or a.uidset_digest != b.uidset_digest for a, b in zip(emitted[:idx], entries[:idx]))
                or entries[idx].uidset_digest != emitted[idx].uidset_digest):
            return
        stamp = attempt["stamps"][idx]
        generated = entries[idx].identity_digest == digest
        stored_id = attempt["stored"].get(idx)
        if stamp is None or observed not in (None, stamp):
            return
        if stored_id is None:
            # The cold cursor can recognize the descriptor without storing the note.
            # Admit its later warm rewrite to reads only; durable writes still need both rows.
            return True if generated else None
        if target >= stored_id:
            return
        rows = self._store.get_batch([target, stored_id])
        prior, current = rows.get(target), rows.get(stored_id)
        conversation = _normalize_conversation_id_value(self._conversation_id)
        if (not prior or not current or prior.get("role") != "user" or current.get("role") != "user"
                or any(r.get("session_id") != self._session_id for r in (prior, current))
                # A legacy recovered row may carry no conversation id (NULL or blank); the new row never may.
                or _normalize_conversation_id_value(prior.get("conversation_id")) not in (conversation, "")
                or _normalize_conversation_id_value(current.get("conversation_id")) != conversation
                or prior.get("observed_at") is None or prior["observed_at"] == current.get("observed_at")
                or not generated and self._message_replay_identity(prior, stored_row=True)
                != self._message_replay_identity(current, stored_row=True)):
            return
        # Only assistant/tool followers or the observed generated note may intervene.
        # Page through every row between them: a long tool run must not hide the link (review: no follower cap).
        start = target + 1
        while start < stored_id:
            followers = self._store.get_range(str(self._session_id), start_id=start, end_id=stored_id - 1,
                                              limit=256, conversation_id=conversation, include_blank_conversation=True)
            if any(r.get("role") not in {"assistant", "tool"} and not (
                    observed is not None and ingest_ledger.stamp_text(r.get("observed_at")) == observed
                    and ingest_ledger.identity_digest(salt, r) == digest) for r in followers):
                return
            if len(followers) < 256:
                break
            start = followers[-1]["store_id"] + 1
        if self._store.get_message_relations([target], "alt_stamp"):
            return  # the live receipt already consumed this occurrence
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='message_relations'").fetchone() and conn.execute(
                "SELECT 1 FROM message_relations WHERE kind='possible_replay_of' AND related_store_id=? "
                "AND observed_at IS NULL", (target,)).fetchone():  # a borrowed-stamp link never consumes its target
            return
        if generated:
            if observed is None:
                conn.execute("UPDATE ledger_emissions SET observed_stamp=? WHERE emission_id=? AND observed_stamp IS NULL",
                             (stamp, emission))
            return True  # Keep admitting the later warm rewrite; row guards still own every write.
        else:
            # A source keeps its one link (the borrowed-stamp linker runs first); the alt_stamp read above
            # ensured the relation table.
            if not conn.execute("SELECT 1 FROM message_relations WHERE kind='possible_replay_of' AND store_id=? LIMIT 1",
                                (stored_id,)).fetchone():
                self._store.add_message_relations([[(stored_id, "possible_replay_of", target, None, None)]])
            return False

    @staticmethod
    def _identity_anchor_occurrence_keys(row) -> dict:
        # _row_id is the host's insertion address, reassigned during compaction, not an event id.
        return {key: value for key, value in row.items()
                if (key.endswith("_id") or key.endswith("_uid")) and key != "_row_id"}

    def _identity_anchor_observe_recovery(self) -> None:
        """Capture the emitted object's own host stamp while its generated bytes still survive."""
        for receipt in getattr(self, "_identity_anchor_recoveries", ()):
            if receipt.get("blocked") or receipt["used"] or receipt["stamp"] is not None:
                continue
            row = receipt["row"]
            if (row.get("role") == "user" and row.get("content") == receipt["content"]
                    and self._identity_anchor_occurrence_keys(row) == receipt["keys"]):
                receipt["stamp"] = _normalize_observed_at(row.get("timestamp"))

    def _identity_anchor_recovery_stamp(self, messages, idx, stamps, copies, chain) -> list:
        """One live positional replacement of LCM's own recovery row; every uncertainty stores.

        Equal stamps, equal normalized text, alternate stamps and copied dicts cannot stand in for
        the exact emitted object. Only the stamp observed while its generated bytes survived proves the
        rewrite; a stamp first seen after it could be a distinct resend, so it stores. Persist the alias
        through the caller's plan; cold replays use R1.
        """
        from .reconcile import _proof_user_identity
        from .store import _normalize_conversation_id_value

        receipts = getattr(self, "_identity_anchor_recoveries", ())
        own = [r for r in receipts if r["row"] is messages[idx]]
        if len(own) != 1:
            return []
        receipt, stamp = own[0], stamps.get(idx)
        if (receipt.get("blocked") or receipt["used"] or stamp is None
                or receipt["store"] is not self._store or receipt["home"] != str(self._hermes_home)
                or receipt["conversation"] != str(self._conversation_id)
                or idx != receipt["index"] or messages[idx].get("role") != "user"
                or self._identity_anchor_occurrence_keys(messages[idx]) != receipt["keys"]
                or receipt["stamp"] is None or stamp != receipt["stamp"] or len(copies) != 1):
            return []
        scope = [str(self._session_id), *chain]
        if receipt["session"] not in scope:
            return []
        store_id = int(copies[0]["store_id"])
        if any(r.get("store_id") == store_id for r in receipts) or store_id > receipt["max_store_id"]:
            return []
        row = self._store.get_batch([store_id]).get(store_id)
        conversation = _normalize_conversation_id_value(self._conversation_id)
        if (not row or row.get("session_id") not in scope or row.get("role") != "user"
                or _normalize_conversation_id_value(row.get("conversation_id")) != conversation
                or row.get("observed_at") is None or row["observed_at"] == stamp
                or _proof_user_identity(self._message_replay_identity(row, stored_row=True))
                != _proof_user_identity(self._message_replay_identity(messages[idx], strip_carrier=False))):
            return []
        for session in scope:
            followers = self._store.get_range(session, start_id=store_id + 1, limit=257,
                                              conversation_id=conversation, include_blank_conversation=True)
            if len(followers) == 257 or any(r.get("role") not in {"assistant", "tool"} for r in followers):
                return []
        receipt.update(used=True, store_id=store_id)
        return [row]

    @staticmethod
    def _identity_anchor_carried_stamp(messages, idx, stamps, copies, previous, chain, *, distinct=False) -> list:
        """#1501: exact adjacent occurrence proof for the host's carried predecessor stamp.

        Candidates already have today's content identity, verified scope and single-consumption filter.
        A tolerated copy keeps its stamp, so it cannot independently prove the next carried copy.
        The host folds consecutive user content only: the predecessor and its match must be user rows,
        the stamp must move forward, and an identical predecessor text gives no positional proof
        (``distinct``: the caller compares both rows in the matching identity form).
        """
        if (idx < 1 or not distinct or not chain or messages[idx].get("message_uid") or messages[idx].get("role") != "user"
                or len(previous) != 1 or stamps.get(idx - 1) is None or stamps.get(idx) is None
                or stamps[idx] <= stamps[idx - 1] or messages[idx - 1].get("role") != "user"
                or messages[idx - 1].get("content") == messages[idx].get("content")):
            return []
        prior = previous[0]
        if prior.get("role") != "user" or prior.get("observed_at") != stamps[idx - 1]:
            return []
        return [row for row in copies if int(row["store_id"]) == int(prior["store_id"]) + 1
                and row.get("observed_at") == stamps[idx - 1]]

    def _identity_anchor_durable_stamp(self, rows, previous, stamp) -> list:
        """#1501: the carried candidates whose own stored row holds ``stamp``, when the proven predecessor's
        own stored row holds it too, with store-time positional-replacement provenance. A recorded
        alternate stamp (``find_rows_by_observed_at``'s R5 projection) proves another occurrence, never
        a carried stamp, on either row."""
        if not rows or len(previous) != 1:
            return []
        prior = int(previous[0]["store_id"])
        stored = self._store.get_batch(sorted({prior, *(int(row["store_id"]) for row in rows)}))
        if prior not in stored or stored[prior].get("observed_at") != stamp:
            return []
        marked = {int(rel["store_id"]) for rel in self._store.get_message_relations(
            [int(row["store_id"]) for row in rows], "carried_stamp")
            if rel["related_store_id"] == prior and rel["observed_at"] == stamp}
        return [row for row in rows if (stored.get(int(row["store_id"])) or {}).get("observed_at") == stamp
                and int(row["store_id"]) in marked]

    def _identity_anchor_mark_carried(self, messages, stored_at, plan) -> None:
        """Record a new user row taking its absent predecessor's slot at that predecessor's stamp.

        The preceding list row must still be the stored predecessor's predecessor, in this session
        or its verified compression chain. Absence alone (trim, compaction, /new) is not proof.
        Read stored rows right after R is stored; an R3 remainder is stored with a NULL stamp. Only a
        predecessor the prematch's stamp lookup returned can qualify, so other rows cost no read.
        """
        stamped_users = plan.get("stamped_users", ())
        candidates = {idx: store_id for idx, store_id in stored_at.items()
                      if idx > 0 and messages[idx].get("role") == "user" and not messages[idx].get("message_uid")
                      and store_id - 1 in stamped_users}
        if not candidates:
            return
        scope = [str(self._session_id), *self._identity_anchor_chain()]
        stored = self._store.get_batch(sorted({sid for store_id in candidates.values() for sid in (store_id - 1, store_id)}))
        stamps = [_normalize_observed_at(message.get("timestamp")) for message in messages]
        identities = [self._message_replay_identity(message, strip_carrier=False) for message in messages]
        groups = []
        for idx, store_id in candidates.items():
            row, prior = stored.get(store_id) or {}, stored.get(store_id - 1) or {}
            stamp = row.get("observed_at")
            if (row.get("role") != "user" or stamp is None or prior.get("role") != "user"
                    or prior.get("session_id") not in scope or prior.get("observed_at") != stamp):
                continue
            if any(at == stamp and self._anchor_row_admits(identity, prior)
                   for at, identity in zip(stamps, identities)):
                continue
            predecessors = [r for session in scope
                            for r in self._store.get_session_rows_through(session, store_id - 2, 1)]
            before = max(predecessors, key=lambda r: int(r["store_id"]), default=None)
            if (before is None or before.get("observed_at") is None or stamps[idx - 1] != before.get("observed_at")
                    or self._identity_is_lcm_scaffold(messages[idx - 1])
                    or not self._anchor_row_admits(identities[idx - 1], before)):
                continue
            groups.append([(store_id, "carried_stamp", store_id - 1, None, stamp)])
        if groups:
            self._store.add_message_relations(groups)
            if getattr(self, "_ingest_ledger_observations", None) is not None:
                self._ingest_ledger_observations.extend((sid, kind, stamp) for group in groups
                                                       for sid, kind, _related, _ordinal, stamp in group)

    def _identity_anchor_inserted(self, messages, start: int, cursor: int) -> set:
        """#633: indexes in ``[start, cursor)`` the host inserted into the last list LCM ingested (Hermes
        0.21.2+ inserts a /steer row after the newest tool result), by an identity diff of the two lists
        from ``start``. A row that replaces, rewrites or re-merges an ingested one is not inserted. Over
        the diff budget nothing counts as inserted (the v0.24.6 behaviour: the row is not audited)."""
        before = getattr(self, "_last_active_replay_source_identities", None)
        if not before or max(0, len(before) - start) * (len(messages) - start) > _INSERT_DIFF_BUDGET:
            return set()
        now = [self._message_replay_identity(message, strip_carrier=False) for message in messages[start:]]
        opcodes = SequenceMatcher(None, list(before[start:]), now, autojunk=False).get_opcodes()
        return {start + j for tag, _i1, _i2, j1, j2 in opcodes if tag == "insert" for j in range(j1, j2)
                if start + j < cursor}

    def _capture_merged_user_head(self, message, stamped, consumed) -> None:
        """#821: an occurrence-bound host merge marker records the head before R2/R3 matching."""
        from .reconcile import _proof_user_identity

        marker, content = message.get("_merged_turn_prefix"), message.get("content")
        if not isinstance(marker, str) or not isinstance(content, str):
            return
        upstream = content == marker or content.startswith(marker + "\n\n")
        r34 = marker.endswith("\n\n") and content.startswith(marker)
        if upstream == r34:  # ambiguous or absent host form: nothing inferred
            return
        donors = [r for r, _forms in stamped if r.get("role") == "user" and int(r["store_id"]) not in consumed]
        if len(donors) != 1:
            return
        row = donors[0]
        head = {**message, "content": marker[:-2] if r34 else marker}
        live, stored = self._message_replay_identity(head, strip_carrier=False), self._message_replay_identity(row, stored_row=True)
        if _lossy(live) or _lossy(stored) or _proof_user_identity(live) != _proof_user_identity(stored):
            return
        override = self._host_rewrite_override_content(row)
        if override is not None and override != head["content"]:
            return
        store_id = int(row["store_id"])
        try:
            with self._ingest_evidence():
                self._record_ws_host_rewrite(row, head)  # existing payload, protection and skip_unchanged writer
        except Exception as exc:
            self._raise_ingest_busy(exc)
            logger.warning("LCM merge-head capture for store_id %s failed (%s)", store_id, type(exc).__name__)
            return
        self._identity_anchor_text_memo.pop(store_id, None)

    def _identity_anchor_user_row(self, idx, identity, stamp, by_stamp, consumed, matched, plan, view_count, shown) -> None:
        """R2/R3/R5 for one unmatched user row: a recorded witness, an exact unique decomposition,
        the H1 unstable current-turn stamp, else a held head plus a new remainder. Else: new."""
        content = identity[1]
        stamped = [row for row, _forms in by_stamp.get(stamp, ()) if row.get("role") == "user"]
        donors = [row for row in stamped if int(row["store_id"]) not in consumed]
        # R2 witness: a composite LCM itself saw at this stamp, or its rewritten survivor (U alone).
        for group in self._identity_anchor_witnesses(stamped, stamp):
            texts = [self._identity_texts(row) for row in group]
            if self._identity_anchor_group_matches(content, group):
                view = group
            else:
                view = [row for row, text in zip(group, texts) if content in text and row.get("observed_at") != stamp]
                if len(view) != 1 or sum(content in forms for forms in texts) != 1:
                    continue
            if all(int(row["store_id"]) not in consumed for row in view):
                return self._identity_anchor_take(idx, view, consumed, matched, plan)
            # #563: the witnessed composite (or its survivor) is a VIEW of stored occurrences even where
            # the host view also carries them on their own (H2 re-flushes the survivor as a new row):
            # a replay, never a new occurrence; each witnessed form explains one view occurrence.
            form = (tuple(int(row["store_id"]) for row in group), tuple(int(row["store_id"]) for row in view))
            if form not in plan.setdefault("witnessed", set()):
                plan["witnessed"].add(form)
                matched[idx] = list(view)
                plan["replayed"].add(idx)
                return None
        if not donors:
            return self._identity_anchor_constituent_copy(idx, identity, stamp, consumed, matched, plan)
        if "\n\n" not in content:
            return
        # B-ID-1: a row the host view shows as its own occurrence is reserved by it, never a constituent.
        pool = self._identity_anchor_pool(donors, consumed)
        reserved = self._identity_anchor_reserved(pool, shown(idx))
        pool = [row for row in pool if int(row["store_id"]) not in reserved]
        donors = [row for row in donors if int(row["store_id"]) not in reserved]
        pool = self._identity_anchor_eligible(pool, donors, content, stamp)
        pool, runs = self._identity_anchor_scope_unstamped(pool, donors)
        texts = {text for row in pool for text in self._identity_texts(row)}
        donor_texts = {text for row in donors for text in self._identity_texts(row)}
        group, ambiguous = self._identity_anchor_compose(content, texts, pool, donors, consumed, runs=runs)
        if group is not None:
            plan["relations"].append(("composite", stamp, group, None))
            return self._identity_anchor_take(idx, group, consumed, matched, plan)
        if ambiguous:
            return  # several decompositions fit: the composite stays a pending (new) occurrence
        # R5: H1 keeps the absorbing row's stamp on a survivor the persist override rewrote to a row this
        # process stored in the current turn under the host's other stamp (in this session, or in the
        # verified ancestor a mid-turn rotation just closed): that ONE occurrence, aliased.
        scope = {self._session_id, *self._identity_anchor_chain()}
        recent = [entry for entry in getattr(self, "_identity_anchor_recent", ())
                  if entry[0] in scope and entry[1] == identity and entry[3] not in (None, stamp)]
        if (len(recent) == 1 and recent[0][2] not in consumed and view_count(identity) == 1
                and any(content.startswith(text + "\n\n") for text in donor_texts)):
            row = self._store.get_batch([recent[0][2]]).get(recent[0][2])
            # B-ID-2: the cached id names this occurrence only while the row still is it (same store, scope).
            if (row is not None and row.get("role") == "user" and str(row.get("session_id") or "") in scope
                    and recent[0][1] in self._stored_row_forms(row)):
                plan["relations"].append(("alt_stamp", stamp, [row], None))
                return self._identity_anchor_take(idx, [row], consumed, matched, plan)
        # R3: held constituents then a new remainder, stored once with its own stamp unknown.
        partials = [(parts, rest) for parts, rest in _decompositions(content, texts, partial=True) or ()
                    if rest and donor_texts & set(parts) and rest not in texts]
        longest = max((len(parts) for parts, _rest in partials), default=0)
        partials = [(parts, rest) for parts, rest in partials if len(parts) == longest]  # every held part accounted
        if len(partials) == 1:
            parts, rest = partials[0]
            # The host kept the absorbed turn beside its in-place merge, in this same view: the remainder's own
            # occurrence, stamped AFTER the held head, is here (stored already or not), so it is not new. No cut;
            # the composite is stored whole, as before #845. An older row with the same text is another turn
            # (B-ID-1) and does not count.
            if any(form[0] == "user" and at is not None and stamp is not None and at > stamp
                   and form[1].strip() == rest.strip() for at, form in shown(idx, matched_too=True)):
                return
            group = self._identity_anchor_assign(parts, pool, donors, consumed, runs=runs)
            if group is not None:
                consumed.update(int(row["store_id"]) for row in group)
                matched[idx] = group
                plan["remainders"][idx] = (rest, stamp, group, parts)

    def _identity_anchor_scope_unstamped(self, pool, donors) -> tuple:
        """#851: ``(pool, runs)``: an unstamped row stays only inside some donor's run; ``runs`` later binds it
        to the donor its group actually uses (``_identity_anchor_assign``). No unstamped row: no read."""
        if all(row.get("observed_at") is not None for row in pool):
            return pool, {}
        runs = self._identity_anchor_runs(donors)
        return [row for row in pool if row.get("observed_at") is not None
                or any(self._identity_anchor_in_run(row, donor, runs) for donor in donors)], runs

    def _identity_anchor_runs(self, donors) -> dict:
        """#851: store id -> run for the stored rows near each donor, one read per merged window. A run is a
        stretch of a session's user rows of one conversation (a blank legacy id joins any) with no other stored
        row between them: the host merges only back-to-back user messages (#583)."""
        windows: dict[str, list] = defaultdict(list)
        for donor in donors:
            store_id = int(donor["store_id"])
            windows[str(donor["session_id"])].append([max(0, store_id - _POOL_WINDOW), store_id + _POOL_WINDOW])
        runs: dict[int, tuple] = {}
        for session, spans in windows.items():
            merged: list = []
            for lo, hi in sorted(spans):
                if merged and lo <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], hi)
                else:
                    merged.append([lo, hi])
            for lo, hi in merged:
                run = conversation = None
                for row in self._store.get_range(session, start_id=lo, end_id=hi, limit=hi - lo + 1):
                    if row.get("role") != "user":
                        run = conversation = None
                        continue
                    own = str(row.get("conversation_id") or "").strip() or None
                    if run is None or own and conversation and own != conversation:
                        run, conversation = (session, int(row["store_id"])), None
                    conversation = conversation or own
                    runs[int(row["store_id"])] = run
        return runs

    @staticmethod
    def _identity_anchor_in_run(row, donor, runs) -> bool:
        """#851: an unstamped constituent is proven only inside the run of the donor it is composed with."""
        run = runs.get(int(row["store_id"]))
        return (run is not None and run == runs.get(int(donor["store_id"]))
                and abs(int(row["store_id"]) - int(donor["store_id"])) <= _POOL_WINDOW)

    def _identity_anchor_ws_row(self, identity, stamp, rows, consumed) -> Optional[dict]:
        """R1-ws (D-D'): the first unconsumed stored user row at the SAME host stamp whose content differs from
        the view's by edge whitespace only (H1 persists ``prompt.strip()``); stripped texts equal, non-empty."""
        text = identity[1].strip()
        if identity[0] != "user" or not text or stamp is None:
            return None
        for row in rows:
            stored = self._message_replay_identity(row, stored_row=True)
            if (row.get("role") == "user" and int(row["store_id"]) not in consumed
                    and _normalize_observed_at(row.get("observed_at")) == stamp and _ws_equivalent(stored, identity)):
                return row
        return None

    def _identity_anchor_carried_media(self, message, consumed, following):
        """A saved picture or sound after the summary's coverage. Compare the whole suffix literally:
        Hermes can join new words behind a mark too. Only the media text is a rewrite of the stored row."""
        text = message.get("content")
        if (message.get("role") != "user" or message.get("tool_calls") or message.get("tool_call_id")
                or not isinstance(text, str) or not text.startswith("[") or not _MEDIA_MARK_RE.search(text)
                or self._has_independent_api_content(message)):
            return None
        end, nodes = self._verified_lcm_summary_prefix(text)
        if end is None or not text.startswith("\n\n", end) or len(set(nodes)) != len(nodes):
            return None
        covered = self._dag.coverage_end(nodes)
        if not covered:
            return None
        from .config import host_message_uid_mode
        from .host_uid import _valid_uid

        if host_message_uid_mode() == "off":
            rows = self._store.get_range(self._session_id, covered + 1, limit=2, conversation_id=self._conversation_id)
            if not following or len(rows) != 2 or following[0]["store_id"] != rows[1]["store_id"]:
                return None
        else:
            joined = message.get("_absorbed_message_uids")
            if not isinstance(joined, (list, tuple)) or len(joined) != 1 or not _valid_uid(joined[0]):
                return None
            lineage, problem = self._host_uid_lineage_key()
            if problem == "read_error":
                logger.warning("LCM joined media: could not read the lineage; storing it as before")
                return None
            bound = self._store.host_uid_bindings_for(lineage, joined).get(joined[0], ()) if lineage else ()
            if host_message_uid_mode() == "on" and len(bound) > 1:
                rows = self._store.get_batch_chunked([sid for sid, _ in bound])
                bound = [b for b in bound if b[0] not in rows or rows[b[0]]["session_id"] == self._session_id]
            if len(bound) != 1 or bound[0][0] <= covered:
                return None
            sid = bound[0][0]
            rows = self._store.get_range(self._session_id, sid, end_id=sid, conversation_id=self._conversation_id)
            if len(rows) != 1:
                return None
        row = rows[0]
        if row["role"] != "user" or row["store_id"] in consumed:
            return None
        stored = self._message_replay_identity(row, stored_row=True)
        rest = text[end + 2:]
        if not _lossy(stored) and any(rest in (form, _host_media_cut(form))
                                      for form in _host_media_forms(stored[1], row.get("observed_at"))):
            return row, {"role": "user", "content": rest}
        return None

    def _identity_anchor_media_row(self, identity, message, rows, consumed) -> Optional[dict]:
        """The unconsumed user row at the SAME host stamp that holds this message's pictures or sound: nothing differs but the
        marks Hermes puts in their place, or the text it added behind them for the turn. The view's form is recorded whole
        (``_record_ws_host_rewrite``). Never a row that Hermes knows under other ids only, and never a form that the store id
        map could not find again: what is kept of it, read back as a stored row, must be what the map looks for. A mark in it
        that names another file, or a redacted secret, makes two different texts of the two sides."""
        if identity[0] != "user" or not identity[1].strip():
            return None
        from .ingest_protection import redact_sensitive_value
        from .reconcile import _clock, _proof_user_identity

        # In parts also uncut: Hermes adds its task list as one part more, and joins no message of the person to parts.
        raw = normalize_content_value(message.get("content")) or ""
        views, sent = {identity[1], raw} if raw.startswith("[{") else {identity[1]}, _clock(message)
        uncut, joined = _without_send_time(raw, sent), bool(message.get("_merged_turn_prefix"))
        asked = _proof_user_identity((identity[0], _without_send_time(identity[1], sent), *identity[2:]))
        kept = {"role": "user", "content": redact_sensitive_value(message.get("content"), self._config)}
        for row, forms in rows:
            if row.get("role") != "user" or int(row["store_id"]) in consumed:
                continue
            shown = {_proof_user_identity(self._message_replay_identity({"role": "user", "content": text}, strip_carrier=False))
                     for stored in forms for form in _host_media_forms(stored[1], sent) for text in (form, _host_media_cut(form))
                     if _host_media_uncut(text, uncut, joined)}
            if ((asked in shown or not joined and any(
                    _host_media_grown(stored[1], view, sent) for stored in forms for view in views))
                    and self._identity_anchor_same_uid(message, row)):
                found = self._message_replay_identity(kept, stored_row=True)
                looked_for = self._message_replay_identity(message, strip_carrier=False)
                return row if _proof_user_identity(found) == _proof_user_identity(looked_for) else None
        return None

    def _identity_anchor_note_media(self, messages) -> None:
        """A cold list is first compared with the stored rows in order, and without host ids only that recognises the answers
        behind a picture: record the picture's saved form before it. The pre-match does the same for a list that goes on.
        Also where an older version stored that form as a row of its own: the message then stands for its first row again."""
        if not identity_anchor_enabled() or not self._session_id:
            return
        from .reconcile import _clock

        asked = {}
        for message in messages:
            stamp = _clock(message)
            if message.get("role") == "user" and stamp is not None and _MEDIA_MARK_RE.search(
                    normalize_content_value(message.get("content")) or ""):
                asked[stamp] = message
        if not asked:
            return
        try:
            rows = self._store.find_rows_by_observed_at(
                str(self._conversation_id or ""), [str(self._session_id), *self._identity_anchor_chain()], sorted(asked))
            self._load_host_rewrite_overrides(rows)
            for stamp, message in asked.items():
                identity = self._message_replay_identity(message, strip_carrier=False)
                held = [(row, forms) for row in rows if row.get("observed_at") == stamp
                        and identity not in (forms := self._stored_row_forms(row))]
                if row := self._identity_anchor_media_row(identity, message, held, ()):
                    with self._ingest_evidence():
                        self._record_ws_host_rewrite(row, message)
        except Exception as exc:
            self._raise_ingest_busy(exc)
            logger.warning("LCM picture messages could not be compared (%s); storing them as before", type(exc).__name__)

    def _identity_anchor_same_uid(self, message, row) -> bool:
        """False only when both sides have host ids and they differ."""
        from .config import host_message_uid_mode
        from .host_uid import _valid_uid

        uid = message.get("message_uid")
        if not _valid_uid(uid) or host_message_uid_mode() == "off":
            return True
        try:
            lineage, problem = self._host_uid_lineage_key()
            if problem == "read_error":  # nothing is known about the ids: stored as before
                return False
            bound = self._store.host_uid_uids_of_stores(lineage, [row["store_id"]]) if lineage is not None else {}
        except Exception as exc:
            self._raise_ingest_busy(exc)
            logger.warning("LCM picture message: its ids could not be read (%s); storing it as before", type(exc).__name__)
            return False
        return uid in bound.get(int(row["store_id"]), {uid})

    def _identity_anchor_carrier_group(self, message, consumed) -> Optional[list]:
        """D-D plan (ii): H1 merged LCM's DAG-verified carrier (R8) with user rows: the remainder's one exact
        R2 decomposition into the stored user run right after the carrier's coverage end, else None (bytes)."""
        if (message.get("role") != "user" or message.get("tool_calls")
                or self._generated_context_carrier_remainder(message) is None):
            return None
        rest = self._message_replay_identity(message)[1]  # the carrier stripped (DAG-verified, #483)
        parts = self._verified_lcm_summary_prefix(normalize_content_value(message.get("content")) or "")[1]
        covered = self._dag.coverage_end(parts) if parts and "\n\n" in rest else None
        if not covered:
            return None
        rows = sorted((row for session in [str(self._session_id), *self._identity_anchor_chain()]
                       for row in self._store.get_range(session, start_id=covered + 1, end_id=covered + _POOL_WINDOW,
                                                        limit=_POOL_WINDOW)), key=lambda row: int(row["store_id"]))
        run = []
        for row in rows:  # the host merged consecutive user rows: the run ends at the first other row
            if row.get("role") != "user" or int(row["store_id"]) in consumed:
                break
            run.append(row)
        self._load_host_rewrite_overrides(run)
        forms = [{form[1] for form in self._stored_row_forms(row)} for row in run]
        found = _decompositions(rest, set().union(*forms), partial=False) if run else None
        full = [parts for parts, remainder in found or () if not remainder]
        if len(full) != 1 or len(full[0]) > len(run) or any(text not in forms[i] for i, text in enumerate(full[0])):
            return None
        return run[:len(full[0])]

    def _identity_anchor_emitted_carriers(self, identity_messages, proof, carriers) -> dict:
        """#1000: ``{idx: entry}`` for each carrier descriptor of the active proof that the view still holds as the
        occurrence LCM emitted: projected at its own recorded output index (continuity), and not retired. A
        prefix and ordinal alone also bind a later byte-equal row (a NEW turn); the index does not. A carrier
        once held this way and now absent from that index is retired: no later pass binds it (process-local)."""
        from .reconcile import _carrier_emission_key, _project_emitted_occurrences

        held = {}
        for idx, entry in enumerate(_project_emitted_occurrences(identity_messages, proof=proof).entries):
            if entry.kind == "carrier" and entry.output_index == idx:
                held[_carrier_emission_key(entry)] = (idx, entry)
        seen, retired = self._emitted_carrier_ledger()
        out = {}
        for descriptor in carriers:
            key = _carrier_emission_key(descriptor)
            if key in retired:
                continue
            if key in held:
                seen[key] = None
                out[held[key][0]] = held[key][1]
            elif key in seen:
                retired[key] = None
        for ledger in (seen, retired):  # bounded: the oldest keys go first
            while len(ledger) > _CARRIER_LEDGER_CAP:
                del ledger[next(iter(ledger))]
        return out

    def _emitted_carrier_ledger(self) -> tuple[dict, dict]:
        """#1000: carrier keys held at their emitted index (seen), and those since absent (retired)."""
        if getattr(self, "_emitted_carriers_seen", None) is None:
            self._emitted_carriers_seen, self._emitted_carriers_retired = {}, {}
        return self._emitted_carriers_seen, self._emitted_carriers_retired

    def _identity_anchor_emitted_carrier(self, message, entry, chain) -> Optional[list]:
        """#1000: ``[U]`` when ``entry`` (the view's occurrence LCM emitted, see above) is a carrier formed around
        its stored user row U (``retained_source``) and the carrier's remainder is exactly U's stored text: a
        replay of U, generated content whether or not another occurrence in the view already matched U. U must
        be a user row of this session or a verified ancestor, in the bound conversation. Any failed check
        returns None and the row is stored, as before (a host row merged behind the carrier makes the
        remainder longer than U)."""
        source = entry.retained_source if entry is not None and entry.kind == "carrier" else None
        store_id = source.get("store_id") if source is not None else None
        if type(store_id) is not int or message.get("role") != "user" or message.get("tool_calls"):
            return None
        row = self._store.get_batch([store_id]).get(store_id)
        if (row is None or row.get("role") != "user" or int(row["store_id"]) != store_id
                or str(row.get("session_id") or "") not in {str(self._session_id), *chain}
                or str(row.get("conversation_id") or "") != str(self._conversation_id or "")):
            return None
        self._load_host_rewrite_overrides([row])
        return [row] if entry.effective_identity[1] in self._identity_texts(row) else None

    def _identity_anchor_constituent_copy(self, idx, identity, stamp, consumed, matched, plan) -> None:
        """R3 + R5: a later timestamped copy of a remainder U whose own stamp was unknown: the host view
        carries it right after the occurrence of its composite's stamp donor R (the recorded relation
        orders R before U). That ONE NULL-stamped U is this occurrence; its stamp is backfilled."""
        previous = max((i for i in matched if i < idx), default=None)
        if previous is None or len(matched[previous]) != 1:
            return
        head = matched[previous][0]
        for group in self._identity_anchor_witnesses([head], head.get("observed_at")):
            members = [row for row in group[group.index(next(r for r in group if int(r["store_id"]) == int(head["store_id"]))) + 1:]
                       if row.get("observed_at") is None and int(row["store_id"]) not in consumed
                       and not _lossy(identity) and identity in self._stored_row_forms(row)]
            if len(members) == 1:
                plan["backfill"].append((int(members[0]["store_id"]), stamp))
                return self._identity_anchor_take(idx, members, consumed, matched, plan)

    def _identity_anchor_compose(self, content, texts, pool, donors, consumed, runs=None) -> tuple:
        """R2 form (i): ``(group, ambiguous)``; ``group`` is the one exact, unique, ordered decomposition
        of ``content`` into stored occurrences (a stamp donor among them), each used once."""
        donor_texts = {text for row in donors for text in self._identity_texts(row)}
        found = _decompositions(content, texts, partial=False)
        if found is None:  # T3: search budget spent: ambiguous, the composite is stored whole
            return None, True
        full = [parts for parts, rest in found if not rest and donor_texts & set(parts)]
        group = self._identity_anchor_assign(full[0], pool, donors, consumed, runs=runs) if len(full) == 1 else None
        return group, len(full) > 1 or bool(full) and group is None

    def _identity_anchor_group_matches(self, content, group) -> bool:
        """A witnessed composite in one unique ordered choice of admissible constituent forms."""
        forms = [self._identity_texts(row) for row in group]
        raw = [self._message_replay_identity(row, stored_row=True)[1] for row in group]
        if content == "\n\n".join(raw) and all(text in forms[i] for i, text in enumerate(raw)):
            return True  # keep the existing occurrence-bound raw witness, including repeated texts
        found = _decompositions(content, set().union(*forms), partial=False) if forms else None
        full = [parts for parts, rest in found or () if not rest]
        return (len(full) == 1 and len(full[0]) == len(group)
                and all(text in forms[i] and sum(text in f for f in forms) == 1
                        for i, text in enumerate(full[0])))

    def _identity_anchor_eligible(self, pool, donors, content, stamp) -> list:
        """#821: older rows replay only as one whole recorded composite behind the donor head."""
        newer = [row for row in pool if row.get("observed_at") is None or float(row["observed_at"]) >= stamp]
        older = {int(row["store_id"]): row for row in pool if row not in newer}
        tails = {content[len(text) + 2:] for row in donors for text in self._identity_texts(row)
                 if content.startswith(text + "\n\n") and "\n\n" in content[len(text) + 2:]}
        if not older or not tails:
            return newer
        groups = {tuple(int(row["store_id"]) for row in group): group
                  for group in self._identity_anchor_witnesses(list(older.values()), stamp, older=True)
                  if len(group) >= 2 and all(int(row["store_id"]) in older for row in group)
                  and any(self._identity_anchor_group_matches(tail, group) for tail in tails)}
        return newer + next(iter(groups.values())) if len(groups) == 1 else newer

    def _identity_anchor_take(self, idx, rows, consumed, matched, plan) -> None:
        consumed.update(int(row["store_id"]) for row in rows)
        matched[idx] = list(rows)
        plan["replayed"].add(idx)

    def _identity_anchor_witnesses(self, donors, stamp, *, older=False) -> list:
        """Recorded composite groups at ``stamp`` (or older), headed by a donor, in order."""
        groups: dict[tuple, list] = defaultdict(list)
        for rel in self._store.get_message_relations([int(row["store_id"]) for row in donors], "composite"):
            eligible = (rel["observed_at"] is not None and float(rel["observed_at"]) < stamp) if older else rel["observed_at"] == stamp
            if eligible and rel["related_store_id"] is not None:
                groups[(rel["store_id"], rel["created_at"])].append((int(rel["ordinal"] or 0), int(rel["related_store_id"])))
        out = []
        for members in groups.values():
            ids = [store_id for _ordinal, store_id in sorted(members)]
            found = self._store.get_batch(ids)
            if len(found) == len(ids):
                out.append([found[store_id] for store_id in ids])
        return out

    def _identity_anchor_pool(self, donors, consumed) -> list:
        """Candidate constituents: unconsumed user rows of the lineage near each stamp donor, plus the
        bound session's recent rows (bounded). The caller drops rows the host view shows as their own
        occurrences (B-ID-1) before it decomposes."""
        rows: dict[int, dict] = {}
        for donor in donors:
            store_id = int(donor["store_id"])
            for row in self._store.get_range(str(donor["session_id"]), start_id=max(0, store_id - _POOL_WINDOW),
                                             end_id=store_id + _POOL_WINDOW, limit=2 * _POOL_WINDOW + 1):
                rows[int(row["store_id"])] = row
        for row in self._store.get_session_tail(str(self._session_id), limit=64):
            rows[int(row["store_id"])] = row
        return [row for store_id, row in sorted(rows.items())
                if row.get("role") == "user" and store_id not in consumed]

    def _identity_anchor_reserved(self, pool, shown: Counter) -> set:
        """B-ID-1: store ids of ``pool`` rows the view's ``shown`` occurrences ``{(stamp, form): n}`` hold as their
        own (``_reserve_shown``), a stamped row also under its recorded R5 alias stamps (B-ID-3)."""
        aliases: dict = defaultdict(set)
        for rel in self._store.get_message_relations([int(row["store_id"]) for row in pool], "alt_stamp"):
            if _normalize_observed_at(rel["observed_at"]) is not None:
                aliases[int(rel["store_id"])].add(_normalize_observed_at(rel["observed_at"]))
        return _reserve_shown(pool, self._stored_row_forms, list(enumerate(shown.elements())), aliases) if pool else set()

    def _identity_anchor_assign(self, parts, pool, donors, consumed, runs=None) -> Optional[list]:
        """Bind each part to one stored occurrence (a donor first), each used once;
        an override collision cannot choose between rows whose raw forms differ from the part.
        ``pool`` holds no row the host view shows as its own occurrence (B-ID-1).
        #851: an unstamped row binds only inside the run of a donor in the same group: one attempt per donor;
        distinct groups from different donors are ambiguous (None)."""
        if not runs:
            return self._identity_anchor_bind(parts, pool, donors, consumed)
        found: dict[tuple, list] = {}
        for donor in donors:
            scoped = [row for row in pool
                      if row.get("observed_at") is not None or self._identity_anchor_in_run(row, donor, runs)]
            group = self._identity_anchor_bind(parts, scoped, donors, consumed)
            if group is not None and int(donor["store_id"]) in {int(row["store_id"]) for row in group}:
                found[tuple(int(row["store_id"]) for row in group)] = group
        return next(iter(found.values())) if len(found) == 1 else None

    def _identity_anchor_bind(self, parts, pool, donors, consumed) -> Optional[list]:
        taken: set[int] = set(consumed)
        donor_ids = {int(row["store_id"]) for row in donors}
        group = []
        for text in parts:
            options = sorted((row for row in pool if text in self._identity_texts(row)
                              and int(row["store_id"]) not in taken),
                             key=lambda row: (int(row["store_id"]) not in donor_ids, int(row["store_id"])))
            if not options or len(options) > 1 and any(
                self._message_replay_identity(row, stored_row=True)[1] != text for row in options
            ):
                return None
            taken.add(int(options[0]["store_id"]))
            group.append(options[0])
        return group

    def _identity_anchor_tool_segments(self, messages, cursor: int, hits: set, matched, proven=()) -> None:
        """An assistant tool-call segment is replayed whole or not at all, except a stored segment whose
        only new rows are trailing results resuming in place on its session's newest row. ``proven``
        rows (the audited prefix's positional replays) stay replayed."""
        index, n = max(cursor, 0), len(messages)
        while index < n:
            if str(messages[index].get("role") or "") == "assistant" and messages[index].get("tool_calls"):
                end = index + 1
                while end < n and str(messages[end].get("role") or "") == "tool":
                    end += 1
                held = [k for k in range(index, end) if k in hits]
                resumes = bool(held) and held == list(range(index, index + len(held))) and len(held) < end - index
                if resumes:
                    last = max((row for k in held for row in matched.get(k, ())), key=lambda r: int(r["store_id"]),
                               default=None)
                    tail = self._store.get_session_tail(str(last["session_id"]), limit=1) if last else None
                    resumes = bool(tail) and int(tail[-1]["store_id"]) == int(last["store_id"])
                if len(held) != end - index and not resumes:
                    hits.difference_update(k for k in range(index, end) if k not in proven)
                index = end
            else:
                index += 1

    def _identity_anchor_backfill_prefix(self, messages, identity_messages, cursor: int) -> list:
        """R5 NULL backfill for a reconciled or same-call accepted compaction prefix: a stamped row whose occurrence-bound mapped row
        (#488 mapper) has ``observed_at`` NULL and the exact identity, when no other mapped NULL row shares
        that identity and no stored row already holds it at that stamp."""
        pairs = [(idx, _normalize_observed_at(messages[idx].get("timestamp"))) for idx in range(min(cursor, len(messages)))]
        pairs = [(idx, stamp) for idx, stamp in pairs if stamp is not None]
        if not identity_anchor_enabled() or not pairs:
            return []
        saved = getattr(self, "_current_compress_placeholder_identity_counts", None)
        try:
            mapping = self._get_store_id_map_for_messages(messages[:cursor], uid_first=False)
        finally:
            self._current_compress_placeholder_identity_counts = saved
        rows = self._store.get_batch(sorted({mapping[id(messages[i])] for i, _s in pairs if id(messages[i]) in mapping}))
        null = {store_id: row for store_id, row in rows.items() if row.get("observed_at") is None}
        if not null:
            return []
        identity_of = {store_id: self._message_replay_identity(row, stored_row=True) for store_id, row in null.items()}
        counts = defaultdict(int)
        for identity in identity_of.values():
            counts[identity] += 1
        anchored = self._store.find_rows_by_observed_at(
            str(self._conversation_id or ""), [str(self._session_id), *self._identity_anchor_chain()],
            [stamp for _idx, stamp in pairs],
        )
        held = {(float(row["observed_at"]), self._message_replay_identity(row, stored_row=True)) for row in anchored}
        out = []
        for idx, stamp in pairs:
            store_id = mapping.get(id(messages[idx]))
            identity = self._message_replay_identity(identity_messages[idx], strip_carrier=False)
            if (store_id in null and not _lossy(identity) and identity == identity_of[store_id]
                    and counts[identity] == 1 and (stamp, identity) not in held):
                out.append((store_id, stamp))
        return out

    # -- R4: coverage bound to the summarizer input ----------------------------

    def _identity_anchor_summary_input(self, chunk, full_map, view=(), raw_chunk=(), budget=None,
                                       accounted_ids=(), copy_lookup=None, prepared_witnesses=None, *,
                                       prepared_end=None, fresh_tail_start=None, hidden_budget=None, note_walk=None) -> Optional[list]:
        """The summarizer input for ``chunk`` built TOGETHER with what each input row may claim:
        ``[(input_row, [store_id, ...]), ...]``, ``[]`` (no leaf can start), or None (today's input).
        - A live composite LCM recorded (R2 witness) claims its constituents: their text is in it.
        - #581: every other owned row above the frontier that no live row maps, and that no unmapped
          occurrence of the host ``view`` accounts for (occurrence for occurrence: one live row never
          hides two stored ones), is REHYDRATED from its stored bytes, in store order, and claims only
          itself; the leaf is a bounded contiguous prefix of the owned rows (store_complete.py).
        Nothing is claimed without its text in the input; rows with valid coverage (<= frontier) keep it."""
        if not identity_anchor_enabled() or not isinstance(full_map, dict) or not (chunk or budget) or (raw_chunk and not chunk):
            return None  # an empty chunk is the #581 hidden-backlog leaf, never a chunk of dependent replies
        frontier, mapped = self._store_complete_frontier(), set(full_map.values())
        carry = self._load_compression_carry_ranges()

        def owned(row) -> bool:
            return self._identity_anchor_owned(row, carry)

        claimed: set[int] = set()
        claims: dict[int, list] = {}
        shown: Optional[Counter] = None  # the view's unmapped occurrences, built once on first need
        in_view: set[int] = set()  # id() of the view objects, built with ``shown``
        self._identity_anchor_text_memo = {}
        scope = [str(self._session_id), *self._identity_anchor_chain()]

        def outstanding_witness(message, group):
            ids = [int(row["store_id"]) for row in group if owned(row) and int(row["store_id"]) > frontier]
            if prepared_witnesses is not None:
                prepared_witnesses[id(message)] = ids
            return [sid for sid in ids if sid not in mapped and sid not in claimed]

        def user_donors(stamp):
            return [row for row in self._store.find_rows_by_observed_at(str(self._conversation_id or ""), scope, [stamp])
                    if row.get("role") == "user"]

        def composite_groups(content, donors, stamp):
            return [group for group in self._identity_anchor_witnesses(donors, stamp)
                    if self._identity_anchor_group_matches(content, group)] if donors else []

        for message in chunk:
            stamp = _normalize_observed_at(message.get("timestamp"))
            if id(message) in full_map:
                if prepared_witnesses is not None and message.get("role") == "user":
                    content = self._message_replay_identity(message, strip_carrier=False)[1]
                    if "\n\n" in content:
                        if self._generated_context_carrier_remainder(message) is not None:
                            group = self._identity_anchor_carrier_group(message, set())
                            if group:
                                outstanding_witness(message, group)
                        elif stamp is not None:
                            groups = composite_groups(content, user_donors(stamp), stamp)
                            if len(groups) == 1:
                                outstanding_witness(message, groups[0])
                            elif groups:
                                prepared_witnesses[id(message)] = None
                continue
            if stamp is None:  # D-D plan (ii): LCM's carrier merged with stored rows claims them (text in it)
                group = self._identity_anchor_carrier_group(message, set()) or ()
                ids = outstanding_witness(message, group)
                if ids:
                    claimed.update(ids)
                    claims[id(message)] = ids
                continue
            # #563: a live row the ordered mapper left unmapped (the host put it after a row stored
            # later) claims its R1-key occurrence; its own bytes are this input row.
            store_id = self._identity_anchor_key_occurrence(message, mapped | claimed, carry)
            if store_id is not None:
                claimed.add(store_id)
                claims[id(message)] = [store_id]
                continue
            if message.get("role") != "user":
                continue
            donors = user_donors(stamp)
            content = self._message_replay_identity(message, strip_carrier=False)[1]
            groups = composite_groups(content, donors, stamp)
            if not groups and donors and "\n\n" in content:  # LCM observes the exact composite here (form i)
                # B-ID-1 (PR #590 r2): a row a live view row maps, or that the view's unmapped occurrences hold
                # as their own (the ingest site's reservation), is never a constituent. Over-reservation only
                # leaves the composite uncomposed: its text claims nothing (duplication, never a claim).
                if shown is None:
                    shown = Counter(self._identity_anchor_view_key(m) for m in view if id(m) not in full_map)
                    shown.pop(None, None)
                    in_view = {id(m) for m in view}
                pool = self._identity_anchor_pool(donors, mapped)
                # Only a view object's own occurrence is in ``shown``: a row that is not one (a stored row the
                # #581 input carries) subtracting its key would release another view row's reservation.
                own = self._identity_anchor_view_key(message) if id(message) in in_view else None
                reserved = self._identity_anchor_reserved(pool, shown - Counter([own] if own else []))
                pool = [row for row in pool if int(row["store_id"]) not in reserved]
                donors = [row for row in donors if int(row["store_id"]) not in mapped | reserved]
                pool = self._identity_anchor_eligible(pool, donors, content, stamp)
                pool, runs = self._identity_anchor_scope_unstamped(pool, donors)
                group, _ambiguous = self._identity_anchor_compose(
                    content, {text for row in pool for text in self._identity_texts(row)}, pool, donors, set(), runs=runs
                ) if donors else (None, False)
                if group is not None:
                    self._store.add_message_relations([_composite_relation(group, stamp)])
                    groups = [group]
            if len(groups) == 1:
                ids = outstanding_witness(message, groups[0])
                claimed.update(ids)
                claims[id(message)] = ids
            elif groups and prepared_witnesses is not None:
                prepared_witnesses[id(message)] = None
        # #563: a claim never jumps a row a live row after this chunk maps (a later pass publishes that
        # row; the claim would leave a hole below it). The claim stays pending: gap-fill rehydrates it.
        inside = {id(message) for message in [*chunk, *raw_chunk]}
        bound = min((full_map[id(message)] for message in view if id(message) in full_map
                     and id(message) not in inside and full_map[id(message)] > frontier), default=None)
        if bound is not None and any(store_id > bound for store_id in claimed):
            claims = {key: [store_id for store_id in ids if store_id < bound] for key, ids in claims.items()}
            claimed = {store_id for ids in claims.values() for store_id in ids}
        charged_chunk = chunk
        if uid_recognition_enabled(self):
            charged_chunk = [row if (remainder := self._generated_context_carrier_remainder(row)) is None
                             else {**row, "content": remainder} for row in chunk]
        floor = count_messages_tokens(charged_chunk)
        return self._store_complete_input(chunk, claims, full_map, view, raw_chunk, frontier, carry,
                                          floor if budget is None else max(budget, floor), accounted_ids,
                                          copy_lookup=copy_lookup, allow_retained_escape=note_walk is None and self._retained_escape_enabled,
                                          prepared_end=prepared_end, fresh_tail_start=fresh_tail_start,
                                          hidden_budget=hidden_budget,
                                          **({"note_walk": note_walk} if note_walk is not None else {}))

    def _retained_escape_memo(self) -> dict:
        """Escape-covered identities for the session and its compression ancestors; never a source claim."""
        cache = self.__dict__.setdefault("_retained_escape_memos", {})
        merged = {}
        for session_id in [self._session_id, *self._identity_anchor_chain()]:
            key = self._replay_snapshot_metadata_key("retained_escape", session_id)
            if key in cache:
                for digest, sid in cache[key].items():
                    merged.setdefault(digest, sid)
                continue
            memo = {}
            try:
                payload = self._store.read_metadata_json(key)
                for item in payload if isinstance(payload, list) else ():
                    if not isinstance(item, dict) or not isinstance(item.get("identity_sha256"), str):
                        continue
                    try:
                        sid = int(item.get("store_id"))
                    except (TypeError, ValueError, OverflowError):
                        continue
                    if sid > 0:
                        memo[item["identity_sha256"]] = sid
            except (ValueError, TypeError):  # includes JSONDecodeError from the store's decoder
                logger.debug("LCM retained escape metadata corrupt; caching empty memo", exc_info=True)
                memo = {}
            except Exception:
                logger.debug("LCM retained escape metadata load failed", exc_info=True)
                continue  # retry later; leave this key uncached to prevent a partial write
            cache[key] = memo
            for digest, sid in memo.items():
                merged.setdefault(digest, sid)
        return merged

    def _retained_escape_memo_strict(self) -> tuple[bool, dict]:
        """Read the durable memo even when the ordinary cache contains an empty parse fallback."""
        merged = {}
        try:
            for session_id in [self._session_id, *self._identity_anchor_chain()]:
                key = self._replay_snapshot_metadata_key("retained_escape", session_id)
                payload = self._store.read_metadata_json(key)
                if payload is None:
                    continue
                if not isinstance(payload, list):
                    return False, {}
                for item in payload:
                    digest, sid = item["identity_sha256"], int(item["store_id"])
                    if not isinstance(digest, str) or sid <= 0:
                        return False, {}
                    merged.setdefault(digest, sid)
        except Exception:
            logger.debug("LCM strict retained escape metadata load failed", exc_info=True)
            return False, {}
        return True, merged

    @staticmethod
    def _retained_escape_digest(identity) -> str:
        return hashlib.sha256(json.dumps(list(identity), ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _record_retained_escape(self, escaped, view=None) -> None:
        """#2819: past the cap, a row whose host copy is still in ``view`` (the list the host handed to
        compress) keeps its digests; only rows with no copy in view are trimmed to the 256 highest ids. An
        evicted digest turns its live copy back into an unmapped row with no lineage, and every later pass
        refuses it (#3202). The kept rows are at most the view's distinct digests plus 256."""
        if not escaped:
            return
        try:
            memo = dict(self._retained_escape_memo())
            key = self._replay_snapshot_metadata_key("retained_escape")
            if key not in self._retained_escape_memos:
                return  # this call's metadata load failed
            for sid, row in self._store.get_batch([sid for sid, _role, _kind in escaped]).items():
                for form in self._stored_row_forms(row):
                    memo[self._retained_escape_digest(form)] = sid
            recent = set(sorted(set(memo.values()))[-256:])  # cap rows, not their alternate forms
            if len(recent) < len(set(memo.values())) and view:
                shown = set()
                for message in view:
                    for strip_carrier in (False, True):
                        try:  # a row whose identity cannot be read pins nothing; it never blocks the write
                            shown.add(self._retained_escape_digest(
                                self._message_replay_identity(message, strip_carrier=strip_carrier)))
                        except Exception:
                            continue
                pinned = {sid for digest, sid in memo.items() if digest in shown}
                recent = pinned | set(sorted(set(memo.values()) - pinned)[-256:])
            memo = {digest: sid for digest, sid in memo.items() if sid in recent}
            rows = [{"store_id": sid, "identity_sha256": digest} for digest, sid in sorted(memo.items())]
            self._store.write_metadata_json([key], json.dumps(rows, sort_keys=True), skip_unchanged=True)
            self._retained_escape_memos[key] = memo
        except Exception:
            logger.debug("LCM retained escape metadata write failed", exc_info=True)

    def _retained_escape_covered_view(self, message, frontier=None) -> bool:
        if not self._retained_escape_enabled:
            return False
        memo = self._retained_escape_memo()
        if not memo:
            return False
        frontier = self._store_complete_frontier() if frontier is None else frontier
        for strip_carrier in (False, True):
            identity = self._message_replay_identity(message, strip_carrier=strip_carrier)
            if 0 < memo.get(self._retained_escape_digest(identity), 0) <= frontier:
                return True
        return False

    def _identity_anchor_view_key(self, message) -> Optional[tuple]:
        """A view row's occurrence key ``(stamp, form)`` as the ingest site keys it; None for LCM's own scaffold
        or a lossy identity."""
        if self._identity_is_lcm_scaffold(message):
            return None
        identity = self._message_replay_identity(message, strip_carrier=False)
        return None if identity is None or _lossy(identity) else (_normalize_observed_at(message.get("timestamp")), identity)

    def _identity_anchor_owned(self, row, carry) -> bool:
        store_id, owner = int(row["store_id"]), str(row.get("session_id") or "")
        return owner == self._session_id or any(owner == s and a < store_id <= b for s, a, b in carry)

    def _identity_anchor_key_occurrence(self, message, taken, carry) -> Optional[int]:
        """#563: the owned occurrence above the frontier, in store order, that carries ``message``'s R1
        key (host stamp + full payload identity) and that is not ``taken`` (mapped or claimed)."""
        stamp = _normalize_observed_at(message.get("timestamp"))
        identity = self._message_replay_identity(message, strip_carrier=False) if stamp is not None else None
        if identity is None or _lossy(identity):
            return None
        frontier = int(self._last_compacted_store_id or 0)
        for row in self._store.find_rows_by_observed_at(
            str(self._conversation_id or ""), [str(self._session_id), *self._identity_anchor_chain()], [stamp]
        ):
            store_id = int(row["store_id"])
            if (store_id > frontier and store_id not in taken and self._identity_anchor_owned(row, carry)
                    and identity in self._stored_row_forms(row)):
                return store_id
        return None

    def _identity_anchor_covered_view(self, message, full_map, frontier=None) -> bool:
        """#563: a live user row that no store row maps and whose text is exactly a recorded composite
        (R2 witness) or its survivor, every constituent already covered (at or below the frontier)."""
        if id(message) not in full_map and self._retained_escape_covered_view(message, frontier):
            return True  # #1162: any role, including an unmapped host copy after a cold resume
        stamp = _normalize_observed_at(message.get("timestamp"))
        if message.get("role") != "user" or id(message) in full_map:
            return False
        frontier = int(self._last_compacted_store_id or 0)
        if stamp is None:  # D-D plan (ii): a carrier-headed composite of covered rows
            group = self._identity_anchor_carrier_group(message, set())
            return bool(group) and all(int(row["store_id"]) <= frontier for row in group)
        donors = [row for row in self._store.find_rows_by_observed_at(
            str(self._conversation_id or ""), [str(self._session_id), *self._identity_anchor_chain()], [stamp]
        ) if row.get("role") == "user"]
        content = self._message_replay_identity(message, strip_carrier=False)[1]
        for group in self._identity_anchor_witnesses(donors, stamp) if donors else ():
            texts = [self._identity_texts(row) for row in group]
            view = group if self._identity_anchor_group_matches(content, group) else [
                row for row, text in zip(group, texts) if content in text]
            if view and all(int(row["store_id"]) <= frontier for row in view):
                return True
        return False

    def _identity_anchor_extend_chunk(self, chunk, candidates) -> list:
        """#563: two leaf-chunk ends that can never publish, on H2's merge-turn views and re-flushes.
        - Only live views of covered history (a witnessed composite or its survivor, constituents at
          or below the frontier): they claim nothing, and oldest-first selection picks them again on
          every pass. The chunk takes the views after them and the oldest raw row (or its tool group);
          the views' text stays in the input and claims nothing (their coverage exists).
        - A following live row whose stored occurrence precedes one the chunk covers (the host put a
          row it re-flushed later before it): coverage would skip that occurrence. The chunk takes it."""
        if not chunk or len(chunk) >= len(candidates) or not identity_anchor_enabled():
            return chunk
        full_map, self._identity_anchor_text_memo = self._compress_run.store_ids_by_message_id or {}, {}
        frontier = self._store_complete_frontier()
        end = len(chunk)
        if all(self._identity_anchor_covered_view(message, full_map, frontier) for message in chunk):
            while end < len(candidates) and self._identity_anchor_covered_view(candidates[end], full_map, frontier):
                end += 1
            if end >= len(candidates):
                return chunk
            end += len(self._select_oldest_leaf_chunk(list(candidates[end:]), 1))
        taken, carry = set(full_map.values()), self._load_compression_carry_ranges()
        top = max((full_map[id(message)] for message in candidates[:end] if id(message) in full_map), default=0)
        while end < len(candidates):
            store_id = full_map.get(id(candidates[end]))
            if store_id is None:
                store_id = self._identity_anchor_key_occurrence(candidates[end], taken, carry)
                taken.add(store_id or 0)
            if store_id is None or store_id >= top:
                break
            end += 1
        end = max(len(chunk), tool_group_safe_end(candidates, end)) if end > len(chunk) else end
        return list(candidates[:end])

    # -- writes ----------------------------------------------------------------

    def _identity_anchor_commit(self, plan, remainder_ids: Optional[dict] = None) -> None:
        """Record what the pre-match proved: relation groups (witnesses, alternate stamps, remainders),
        the R5 backfills and the R7 carry. Relations are durable before the carry that relies on them."""
        if remainder_ids is None:
            groups = [[(int(group[0]["store_id"]), "alt_stamp", None, None, stamp)] if kind == "alt_stamp"
                      else _composite_relation(group, stamp) for kind, stamp, group, _extra in plan["relations"]]
        else:  # after the store: only the remainders' groups, which need the new ids
            groups = [_composite_relation(plan["remainders"][idx][2] + [{"store_id": store_id}], plan["remainders"][idx][1])
                      for idx, store_id in remainder_ids.items()]
        if groups:
            self._store.add_message_relations(groups)
            if getattr(self, "_ingest_ledger_observations", None) is not None:
                self._ingest_ledger_observations.extend((sid, kind, stamp) for group in groups
                                                       for sid, kind, _related, _ordinal, stamp in group if kind == "alt_stamp")
        for row, message in plan.get("ws", ()) if remainder_ids is None else ():
            self._record_ws_host_rewrite(row, message)
        self._store.backfill_observed_at_many(plan["backfill"] if remainder_ids is None else ())
        if remainder_ids is None and plan["carry"]:
            self._register_identity_anchor_carry(plan["carry"])

    def _record_ws_host_rewrite(self, row, message) -> None:
        """R1-ws: record the view's form as a #498 host-rewrite override; the stored row is never modified."""
        store_id, stored = int(row["store_id"]), normalize_content_value(row.get("content")) or ""
        identity = self._message_replay_identity(row, stored_row=True)
        self._host_rewrite_state()[0][store_id] = (identity, stored, [message])  # the capture consumes it
        self._capture_host_rewrite(store_id, identity, stored, message)

    def _note_identity_anchor_version(self, store_id, message) -> None:
        """R6: track a changed stored object, or a replay (store_id=None) before its next change."""
        if identity_anchor_enabled():
            versions = [entry for entry in getattr(self, "_identity_anchor_versions", ()) if entry[0] is not message]
            entry = (message, int(store_id)) if store_id is not None else (message, None, message.get("content"))
            self._identity_anchor_versions = (versions + [entry])[-_RECENT_CAP:]

    def _identity_anchor_rewritten(self, messages, cursor: int) -> list:
        """Indexes before ``cursor`` holding a changed stored or replayed host object (R6)."""
        versions = getattr(self, "_identity_anchor_versions", ()) if identity_anchor_enabled() else ()
        return [idx for idx in range(min(cursor, len(messages)))
                if any(entry[0] is messages[idx] and (entry[1] is not None or entry[2] != messages[idx].get("content"))
                       for entry in versions)]

    def _identity_anchor_version_rewind(self, messages, plan) -> None:
        """R6: a rewritten host object whose new bytes the pre-match did not explain as stored
        occurrences (a composite, an alias, a replay) is an occurrence not stored yet, stamped or not:
        the cursor moves back to it; every other row of that range stays a replay (today's positional
        proof)."""
        cursor = plan["cursor"]
        rewritten = [idx for idx in self._identity_anchor_rewritten(messages, cursor)
                     if idx >= plan.get("accepted_prefix", 0) and idx not in plan.get("explained", ())]
        if not rewritten:
            return
        for idx in rewritten:  # a rewound row is a new store now; the host-uid shadow sees it via its store id
            plan.get("matched", {}).pop(idx, None)
        plan["cursor"] = min(rewritten)
        plan["replayed"].update(idx for idx in range(min(rewritten), cursor) if idx not in rewritten)
        plan["replayed"].difference_update(rewritten)

    def _identity_anchor_record_versions(self, stored, *, after_commit=None) -> None:
        """R6: a rewritten host object that this ingest stored as a row of its own is a new version of
        the row it was stored as before: ``supersedes`` relation, both versions' bytes kept. A version
        this ingest recognised as stored occurrences (a composite, a replay) records nothing here."""
        versions = list(getattr(self, "_identity_anchor_versions", ()))
        groups = []
        for message, store_id in stored:
            old = next((entry for entry in versions if entry[0] is message), None)
            if old is not None:
                versions.remove(old)
                if old[1] is not None:  # a replay never represented the matched stored row
                    groups.append([(int(store_id), "supersedes", old[1], None, _normalize_observed_at(message.get("timestamp")))])
        if after_commit is None:
            self._identity_anchor_versions = versions
        else:
            after_commit.append(lambda: setattr(self, "_identity_anchor_versions", versions))
        if groups:
            self._store.add_message_relations(groups)

    def _identity_anchor_record_composite_of(self, stored_ids) -> None:
        """Provenance for stored todo composites; never participates in replay decisions.

        A stored user row gets ``composite_of`` rows only when exactly one decomposition of its text fits
        either rule, counted across both, with every part an earlier stored user row of its own session:
        (i) the LEADING rendered todo block (the #516 span: header, item lines, optional reload notice),
        unstored, then whole stored rows; (ii) whole stored rows only, the first a stored todo row. Parts join with exactly ``"\\n\\n"``. Ambiguity or an over-budget search
        writes nothing. A part text held by more than one row resolves by the host's consecutive-turn merge: several
        held parts link only to a unique run of consecutive session rows in text order, one held part only to the row
        immediately before C (``_composite_of_holders``); anything else writes nothing."""
        from .reconcile import _PRESERVED_TODO_CONTEXT_PREFIX as header, _todo_annotation_span

        groups = []
        for store_id, row in self._store.get_batch(stored_ids).items():
            content = row.get("content")
            if (row.get("role") != "user" or not isinstance(content, str)
                    or header not in content or "\n\n" not in content):
                continue
            by_text = defaultdict(list)
            for sid, text in self._store._conn.execute(
                "SELECT store_id, content FROM messages WHERE conversation_id = ? AND session_id = ? "
                "AND role = 'user' AND store_id < ? AND content != '' AND instr(?, content) > 0",
                (row["conversation_id"], row["session_id"], store_id, content),
            ):
                by_text[text].append(sid)
            fits = _composite_of_splits(content, by_text, header, _todo_annotation_span)
            if fits is None or len(fits) != 1:
                continue
            choices = [by_text[part] for part, held in fits[0] if held]
            if all(len(holders) == 1 for holders in choices):
                chosen = [holders[0] for holders in choices]
                if len(set(chosen)) != len(chosen):
                    continue  # one stored occurrence never stands for two parts
            else:  # identical texts held by several rows: the host merged CONSECUTIVE turns (ruling)
                order = [sid for (sid,) in self._store._conn.execute(
                    "SELECT store_id FROM messages WHERE session_id = ? AND store_id < ? ORDER BY store_id",
                    (row["session_id"], store_id))]
                chosen = _composite_of_holders(choices, order)
                if chosen is None:
                    continue
            held_ids = iter(chosen)
            groups.append([(store_id, "composite_of", next(held_ids) if held else None,
                            ordinal, row.get("observed_at")) for ordinal, (part, held) in enumerate(fits[0])])
        if groups:
            self._store.add_message_relations(groups)

    def _identity_anchor_remember(self, stored) -> None:
        """R5 current-turn window: (session, identity, store_id, observed_at) of user rows just stored."""
        recent = list(getattr(self, "_identity_anchor_recent", ()))
        before = len(recent)
        for identity, store_id, message in stored:
            if identity is not None and identity[0] == "user":
                recent.append((self._session_id, identity, int(store_id), _normalize_observed_at(message.get("timestamp"))))
        if len(recent) > before:
            self._identity_anchor_user_generation = getattr(self, "_identity_anchor_user_generation", 0) + 1
        self._identity_anchor_recent = recent[-_RECENT_CAP:]


def _composite_relation(group, stamp) -> list:
    """One composite relation group, keyed by the constituent whose host stamp the composite carries."""
    head = next((row for row in group if row.get("observed_at") == stamp), group[0])
    return [(int(head["store_id"]), "composite", int(row["store_id"]), ordinal, stamp) for ordinal, row in enumerate(group)]


def _trip_key(message) -> Optional[tuple]:
    """Topic-9 trip witness key: ("call", sorted string ids) for an assistant tool-call row, ("result", id) for a
    tool row, else None (text rows, unreadable or non-string ids: those keep main's result)."""
    try:
        role = message.get("role")
        if role == "tool":
            call_id = message.get("tool_call_id")
            return ("result", call_id) if isinstance(call_id, str) and call_id else None
        if role != "assistant":
            return None
        calls = message.get("tool_calls")
        if isinstance(calls, str):
            calls = json.loads(calls)
        if not isinstance(calls, list) or not calls:
            return None
        ids = [call.get("id") if isinstance(call, dict) else None for call in calls]
        if not all(isinstance(call_id, str) and call_id for call_id in ids):
            return None
        return ("call", tuple(sorted(ids)))
    except Exception:
        return None


def _distinct_from_predecessor(identity_at, idx: int) -> bool:
    """#1501: the view rows ``idx - 1`` and ``idx`` differ in the form occurrence matching compares
    (edge whitespace stripped, structured content canonical); an unknown identity is never distinct."""
    from .reconcile import _proof_user_identity

    if idx < 1:
        return False
    previous, current = identity_at(idx - 1), identity_at(idx)
    return previous is not None and current is not None and _proof_user_identity(previous) != _proof_user_identity(current)


def _lossy(identity) -> bool:
    from .reconcile import _has_lossy_redacted_identity

    return _has_lossy_redacted_identity(identity)


def _raw_remainder(message, remainder) -> Optional[str]:
    """R3's stored bytes: the survivor's raw content must be EXACTLY the matched constituent forms,
    each joined by the host's ``"\n\n"``, then ``"\n\n"`` and the remainder; else None (the
    survivor is stored whole: visible duplication, never a lost or altered separator)."""
    rest, _stamp, _group, parts = remainder
    raw = normalize_content_value(message.get("content")) or ""
    head = "\n\n".join(parts) + "\n\n"
    return raw[len(head):] if raw.startswith(head) and raw[len(head):] == rest else None


def _composite_of_splits(content: str, by_text, header: str, todo_span) -> list[list[tuple[str, bool]]] | None:
    """The decompositions of ``content`` that composite_of rule (i) or (ii) allows, as ``[(part, stored)]``.
    None when a search is over budget or capped, so more splits may exist. A part whose text several rows
    hold still yields its split here; the caller resolves its holder (``_composite_of_holders``) or writes nothing."""
    texts = set(by_text)
    whole = _decompositions(content, texts, partial=False)
    if whole is None or len(whole) >= _MAX_DECOMPOSITIONS:
        return None
    found = [[(part, True) for part in parts] for parts, _rest in whole if parts[0].startswith(header)]
    if not content.startswith(header):
        return found
    # Rule (i): the scaffold is exactly the rendered todo block the #516 identity cut strips; the header
    # alone (no item line) is not a rendered block. It never holds a whole stored row (a stored todo row is
    # rule (ii)), and the host's merge puts exactly one "\n\n" behind it.
    end = todo_span(content, 0)
    scaffold, rest = content[:end], content[end + 2:]
    if (scaffold.split("\n", 1)[0] != header or "\n" not in scaffold or not content.startswith("\n\n", end) or not rest
            or any(scaffold == text or scaffold.startswith(text + "\n\n") or scaffold.endswith("\n\n" + text)
                   or "\n\n" + text + "\n\n" in scaffold for text in texts)):
        return found
    if rest in texts:
        found.append([(scaffold, False), (rest, True)])
    tails = _decompositions(rest, texts, partial=False)
    if tails is None or len(tails) >= _MAX_DECOMPOSITIONS:
        return None
    return found + [[(scaffold, False)] + [(part, True) for part in parts] for parts, _rest in tails]


def _composite_of_holders(choices: list[list[int]], order: list[int]) -> list[int] | None:
    """One stored row per held part when some part's text is held by several rows of C's session
    (``order``: the session's store ids before C, every role). Several parts: exactly one choice whose
    rows are consecutive in store order with no row of any role between them, in text order. One part:
    the row immediately before C, when it holds that text. Anything else: None (no relation)."""
    if len(choices) == 1:
        return [order[-1]] if order and order[-1] in choices[0] else None
    position = {sid: index for index, sid in enumerate(order)}
    rest = [set(holders) for holders in choices[1:]]  # O(1) membership: the walk stays linear in history
    runs = []
    for first in choices[0]:
        run, at = [first], position[first]
        for holders in rest:
            nxt = order[at + 1] if at + 1 < len(order) else None
            if nxt not in holders:
                break
            run.append(nxt)
            at += 1
        else:
            runs.append(run)
            if len(runs) > 1:
                return None
    return runs[0] if len(runs) == 1 else None
