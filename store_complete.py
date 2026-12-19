"""#581 store-complete leaves: a leaf's summarizer input is a bounded, contiguous prefix of the owned
stored rows above the frontier, in store order.

The publication proof (lifecycle_state.py ``stage_compaction_publication``) asks every owned row in
(frontier, covered_end] to be covered or excluded. A leaf built only from the host view could never
prove a row the host no longer shows (a row the host compacted natively, an older duplicate copy),
so publication conflicted forever. Here rows the view shows keep their view content; rows it does
not show ("hidden") are read from the store. The publication proof also rechecks copy exclusions.

Owned = the bound conversation's (and blank-conversation) rows of the bound session plus the carry
set publication uses, including eligible provisional rows a gateway leaf can re-own. Every summarized row counts against the leaf
budget; a leaf may be hidden rows only (it consumes no host row). The leaf ends before the first row
it cannot account for: a row a retained view row maps or shows (fresh tail, later host rows), or a
chunk row the budget cut. Ignore-matched rows keep their stored filter-exclusion proof; a row an
existing summary already covers, a stored system prompt (the anchor rule) and a hidden reply to an
ignored hidden prompt are excluded.
Proven hidden re-ingest copies are excluded only when an earlier owned byte-equal twin is summarized;
the publication transaction rechecks that proof. Equality alone never excludes an occurrence.
Parity: with nothing hidden, claimed or excluded the leaf is today's input, except that one pass
reads ``_SCAN_LIMIT`` owned rows per source (up to ``_SCAN_EXTEND`` pages when only excluded rows
are read); a longer backlog is taken as a prefix and
drains over later passes (never past a row the scan did not read).
"""
from __future__ import annotations

import json
import logging
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

from .aux_session import _DELEGATE_SOURCE
from .config import host_message_uid_mode, identity_anchor_enabled, uid_recognition_enabled
from .escalation import _THRESHOLD_FULL_SWEEP_MIN_CALL_SECONDS
from .fresh_tail import tool_group_safe_end
from .ingest_protection import quarantine_suspicious_assistant_messages
from .lifecycle_state import provisional_publication_owners, select_unpublished_provisional_rows
from .message_analysis import _tool_call_id
from .head_copy import has_head_copy_shape, is_known_head_copy
from .message_content import _TEXT_PART_TYPES, _part_type, normalize_content_value, text_content_for_pattern_matching
from .reconcile import (
    _HERMES_PRUNED_TOOL_PLACEHOLDER,
    _OOB_MESSAGE_BLOCK_RE,
    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
    _emission_identity,
    _has_lossy_redacted_identity,
)
from .store import _MESSAGE_SELECT_COLUMNS, _normalize_observed_at
from .summary_prefix import complete_summary_coverage
from .summary_stamps import stamped_leaf_transcript_cap
from .tokens import count_message_tokens

logger = logging.getLogger(__name__)

_UID_COPY_SOURCES = ContextVar("_UID_COPY_SOURCES", default=None)
_UID_DROP_INPUT = ContextVar("_UID_DROP_INPUT", default=None)
_SCAN_LIMIT = 2000  # owned rows per source page; a larger eligible backlog drains over later passes
_SCAN_EXTEND = 4  # a first tool group open at the cap is re-read once with this many times the page
_COPY_WINDOW = 8000  # store ids before the scanned prefix; a lookup miss leaves the row summarized
_CONTIGUITY = "leaf input cannot form a contiguous stored prefix"
# What Python's str.strip() takes off, as legacy padded conversation ids need it.
_OWNER_WHITESPACE = "".join(char for char in map(chr, range(0x3001)) if char.isspace())


@dataclass
class _UidDropState:
    owner: object
    before: list
    binding: tuple
    uid_trimmed: bool = False
    binding_changed: bool = False
    open_tool_group_logged: bool = False
    scaffold_ids: set[int] = field(default_factory=set)
    legacy_replay: Optional[tuple[list, bool, bool, int]] = None
    # Object id -> (store id, re-resolve UID, base removes or whole scaffold).
    removed: dict[int, tuple[Optional[int], bool, bool]] = field(default_factory=dict)

    def matches_binding(self):
        if self.binding == self.owner._uid_recognition_binding():
            return True
        if not self.binding_changed:
            logger.info("LCM UID drop skipped after rebind: input_rows=%d", len(self.before))
            self.binding_changed = True
        return False


class HiddenBacklog(NamedTuple):
    """#597: bounded scan count; truthiness preserves the existing scheduling decision."""

    rows: int
    truncated: bool

    def __bool__(self) -> bool:
        return self.rows > 0


def _steer_blocks(row) -> tuple:
    """The user's instructions inside a row. Its identity leaves them out, so they are compared on their own."""
    return tuple(_OOB_MESSAGE_BLOCK_RE.findall(normalize_content_value(row.get("content")) or ""))


class StoreCompleteMixin:
    """Mixed into LCMEngine; reads ``self._store``, ``self._lifecycle`` and the identity helpers."""

    _stuck_window_reset_enabled = True  # #3211: engine-only switch
    _retained_escape_enabled = True  # #1162: engine-only kill switch, never a config key

    def _store_complete_frontier(self) -> int:
        """The publication frontier (the lifecycle row), never below the in-process marker. A frontier
        moved by `/lcm rotate apply` (the backup-first operator command) is honoured by design."""
        state = self._lifecycle.get_by_conversation(self._conversation_id) if self._conversation_id else None
        return max(int(self._last_compacted_store_id or 0), int(getattr(state, "current_frontier_store_id", 0) or 0))

    def _store_complete_owned_rows(self, frontier: int, end: Optional[int], carry, scale: int = 1,
                                   excluded_ids=()) -> tuple[list, bool]:
        """Owned rows in (frontier, end] in store order, and whether a source was cut at ``_SCAN_LIMIT``
        x ``scale`` (the rows then stop at the lowest id every source reached). Excluded-only pages
        advance at most ``_SCAN_EXTEND`` pages; retain them for the leaf's contiguity checks."""
        limit = _SCAN_LIMIT * scale
        sources = [(str(self._session_id), frontier, end)] + [
            (source, max(start, frontier), stop if end is None else min(stop, end))
            for source, start, stop in carry if stop > frontier and (end is None or start < end)
        ]
        conn = self._store.connection
        # A store reader without an engine uses head_copy's connection-backed verifier.
        load_coverage = getattr(self, "_load_legacy_coverage_line", None)
        provisional_owners = provisional_publication_owners(conn, self._conversation_id, self._session_id)
        budget = getattr(getattr(self, "_thread_context", None), "foreground_budget", None)
        if budget is not None:
            budget.hidden_count_ownership = carry, provisional_owners
        rows, reached = {}, None
        for source, start, stop in sources:
            page = []
            for _ in range(_SCAN_EXTEND if scale == 1 else 1):
                batch = self._store.get_range(source, start_id=start + 1, end_id=stop, limit=limit,
                                              conversation_id=self._conversation_id, include_blank_conversation=True)
                if owners := provisional_owners.get(source):
                    provisional = select_unpublished_provisional_rows(
                        conn, _MESSAGE_SELECT_COLUMNS, source, owners, start, stop, limit,
                    )
                    if provisional:
                        batch = sorted(batch + [self._store._row_to_dict(row) for row in provisional],
                                       key=lambda row: row["store_id"])[:limit]
                visible = [row for row in batch if not is_known_head_copy(
                    conn, row, load_coverage=load_coverage,
                )]
                page.extend(visible)
                covered = self._store_complete_node_covered([int(row["store_id"]) for row in batch])
                if len(batch) < limit or any(
                    int(row["store_id"]) not in covered and int(row["store_id"]) not in excluded_ids
                    and row.get("role") != "system" and not self._matches_ignore_message_patterns(row, stored_row=True)
                    for row in visible
                ):
                    break
                start = int(batch[-1]["store_id"])
            if len(batch) >= limit:
                last = int(batch[-1]["store_id"])
                reached = last if reached is None else min(reached, last)
            rows.update((int(row["store_id"]), row) for row in page if self._identity_anchor_owned(row, carry))
        return [rows[key] for key in sorted(rows) if reached is None or key <= reached], reached is not None

    def _count_hidden_rows_left(self, frontier: int, visible_ids: dict[int, int] | None, ownership) -> int | None:
        """Bound the hidden backlog using the walk's ownership and the returned view."""
        try:
            first_visible = min((sid for sid in (visible_ids or {}).values() if sid > frontier), default=None)
            if first_visible is None or ownership is None:
                return None
            carry, provisional_owners = ownership
            session = str(self._session_id)
            end = first_visible - 1
            ranges = [(session, frontier, end, provisional_owners.get(session, []))]
            ranges.extend(
                (source, max(start, frontier), min(stop, end), provisional_owners.get(source, []))
                for source, start, stop in carry
                if source != session and max(start, frontier) < min(stop, end)
            )
            with self._store._write_lock:
                return self._store.connection.execute(
                    """
                    WITH hidden_ranges AS (
                        SELECT json_extract(value, '$[0]') AS session_id, json_extract(value, '$[1]') AS start_id,
                               json_extract(value, '$[2]') AS end_id, json_extract(value, '$[3]') AS owners
                        FROM json_each(:ranges)
                    ),
                    provisional AS (
                        SELECT m.store_id FROM hidden_ranges AS r
                        CROSS JOIN json_each(r.owners) AS owner
                        CROSS JOIN messages AS m INDEXED BY idx_msg_conversation_session
                        WHERE m.conversation_id = owner.value AND m.session_id = r.session_id
                          AND m.store_id > r.start_id AND m.store_id <= r.end_id
                          AND COALESCE(m.source, '') != :delegate AND m.role != 'system'
                          AND COALESCE(TRIM(m.conversation_id, :whitespace), '') NOT IN ('', :chat)
                    )
                    SELECT COUNT(*) FROM (
                        SELECT m.store_id FROM hidden_ranges AS r
                        CROSS JOIN messages AS m INDEXED BY idx_msg_session
                        WHERE m.session_id = r.session_id AND m.role != 'system'
                          AND m.store_id > r.start_id AND m.store_id <= r.end_id
                          AND COALESCE(TRIM(m.conversation_id, :whitespace), '') IN ('', :chat)
                        UNION ALL
                        SELECT store_id FROM provisional
                        WHERE store_id NOT IN (
                            SELECT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source
                            WHERE node.source_type = 'messages' AND node.node_id != 0
                              AND source.value IN (SELECT store_id FROM provisional)
                        )
                    )
                    """,
                    {"ranges": json.dumps(ranges), "chat": str(self._conversation_id or "").strip(),
                     "whitespace": _OWNER_WHITESPACE, "delegate": _DELEGATE_SOURCE},
                ).fetchone()[0]
        except Exception:
            logger.debug("LCM hidden rows left count failed", exc_info=True)
            return None

    def _store_complete_node_covered(self, store_ids) -> set:
        """Rows an existing message-sourced summary (any session) already covers: never reclaimed."""
        if not store_ids:
            return set()
        found = self._store.connection.execute(
            "SELECT DISTINCT source.value FROM summary_nodes AS node, json_each(node.source_ids) AS source "
            "WHERE node.source_type = 'messages' AND source.value IN (SELECT value FROM json_each(?))",
            (str(sorted(store_ids)),),
        ).fetchall()
        return {int(row[0]) for row in found}

    def _uid_shown_summary_nodes(self, row):
        text = row.get("content")
        if isinstance(text, list) and all(_part_type(part) in _TEXT_PART_TYPES for part in text):
            text = text_content_for_pattern_matching(text)
        if row.get("role") not in ("user", "assistant") or not isinstance(text, str):
            return ()
        if text.startswith(_PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n"):
            separator, until, found = "\n\n---\n\n", 0, ()
            for header in self._LCM_SUMMARY_PART_HEADER_RE.finditer(text):
                start = header.start()
                if start >= until and text.endswith(separator, 0, start):
                    end, nodes = self._verified_lcm_summary_prefix(text[start:])
                    if nodes:  # the kept request can quote an earlier run: the last one is this list's own
                        found, until = nodes, start + end
            if found:
                return found
        return self._verified_lcm_summary_prefix(text)[1]

    def _rows_covered_by_summaries(self, messages, leaves, *, aside):
        """Prove covered occurrences in whole tool groups, outside anchors and the fresh tail.

        Return coverage, summary head and group proofs, resolved host rows, and the retry boundary.
        """
        resolved = self._host_uid_resolve(messages, covered_aside=True)
        frontier = self._store_complete_frontier()
        folded = self._load_folded_tail_lineage(messages)
        keep = {(self._load_retained_user_anchor_row() or {}).get("store_id"), folded[1]["store_id"] if folded else None}
        leading, tail, original = aside
        candidates = {i: {row["store_id"]} for i, row in resolved.items() if leading <= i < tail}
        ordered = {}
        if self._uid_recognition_allowed():
            ordered = self._ordered_aside_sources(messages, resolved, leading, tail)
            candidates.update((i, ids) for i, ids in ordered.items() if i not in resolved)
        eligible = {i: ids for i, ids in candidates.items() if max(ids) <= frontier and not ids & keep}
        head_proof = self._aside_summary_heads(messages, leading, tail, folded, frontier, candidates, eligible, original)
        if head_proof is None:
            return None
        heads, owners_by_message, displaced = head_proof
        candidates = eligible
        ids = set().union(*candidates.values())
        covered = self._aside_summary_coverage(leaves, ids)
        drop = {i for i, possible in candidates.items() if possible <= covered}
        for i in sorted(drop & ordered.keys()):
            if candidates[i] is not ordered[i]:
                continue  # A resolved ID or a summary carrier's recorded source supplied this proof.
            if own_rows := self._aside_own_rows(messages[i]):
                candidates[i] = candidates[i] & own_rows
                if not candidates[i]:
                    tail = i
                    drop = {j for j in drop if j < tail}
                    break
        owners, groups = {}, {}
        for i, message in enumerate(messages):
            role = message.get("role")
            if role in ("user", "system"):
                owners.clear()
            elif role == "assistant" and (calls := {_tool_call_id(call) for call in message.get("tool_calls") or ()} - {""}):
                groups[i] = {i}
                owners.update((call_id, i) for call_id in calls)
            elif role == "tool" and (owner := owners.get(str(message.get("tool_call_id") or "").strip())) is not None:
                groups[owner].add(i)
        drop = {i for i in drop if messages[i].get("role") in {"user", "assistant", "tool"}
                and (not messages[i].get("tool_calls") or i in groups)
                and not self._has_independent_api_content(messages[i])}
        drop.difference_update(*(group for group in groups.values() if not group <= drop))
        for owner, group in groups.items():
            calls = [_tool_call_id(call) for call in messages[owner]["tool_calls"]]
            results = [str(messages[i].get("tool_call_id") or "").strip() for i in group - {owner}]
            if not all(calls) or len(set(calls)) != len(calls) or Counter(calls) != Counter(results):
                drop.difference_update(group)
        attached = set().union(*groups.values())
        drop.difference_update(i for i in drop.copy() if messages[i].get("role") == "tool" and i not in attached)
        return {i: candidates[i] for i in drop}, heads, groups, owners_by_message, displaced, resolved, tail

    def _aside_summary_heads(self, messages, leading, tail, folded, frontier, matched, candidates, original):
        """A generated head has no source of its own. A carrier still needs its user's source."""
        occurrences = self._compress_occurrences or {}
        placed = self._compress_run.store_ids_by_message_id or {}
        heads, owners, displaced = {}, {}, {}
        for i in range(leading, tail):
            row = messages[i]
            text = text_content_for_pattern_matching(row.get("content"))
            if not has_head_copy_shape(text):
                break
            if self._LCM_SUMMARY_PART_HEADER_RE.match(text) and not any(
                row.get(key) for key in ("api_content", "name", "tool_calls", "tool_call_id")
            ):
                boundary = self._dag.coverage_end(
                    self._uid_shown_summary_nodes(row), conversation_id=self._conversation_id, session_id=self._session_id,
                )
                if not boundary or boundary > frontier:
                    candidates.pop(i, None)
                    break
                if i not in matched and self._survival_scaffold(row, placed) and not row.get("_absorbed_message_uids"):
                    uid = row.get("message_uid")
                    if (isinstance(uid, str) and uid and self._host_uid_engine_uids({uid})
                            or uid is None and not row.get("timestamp")):
                        candidates[i] = set()
                        heads[i] = 0
                        continue
                remainder = self._generated_context_carrier_remainder(row)
                entry, _ = occurrences.get(id(row), (None, None))
                source = None
                index = entry.output_index if entry else None
                if index is not None and index < len(original) and original[index] is row and self._emission_proof_matches_binding(
                    self._active_emission_proof(), self._emission_binding(),
                ):
                    source = (entry.retained_source or {}).get("store_id")
                if source is None and folded and folded[0] is row:
                    source = folded[1]["store_id"]
                if remainder is not None and type(source) is int and source > 0:
                    stored = self._store.get(source)
                    if (stored and stored.get("role") == "user" and stored.get("content") == remainder
                            and (source <= frontier or stored.get("conversation_id") == self._conversation_id
                                 and self._identity_anchor_owned(stored, self._load_compression_carry_ranges()))):
                        if source > frontier:
                            holders = [j for j, message in enumerate(messages)
                                       if i != j and placed.get(id(message)) == source]
                            if holders:
                                proofs = {j: self._aside_claim_row(messages[j], matched.get(j)) for j in (i, *holders)}
                                winners = [j for j, sid in proofs.items() if sid == source]
                                if None in proofs.values() or len(winners) != 1 or source in owners.values():
                                    return None
                                winner = winners[0]
                                owners[id(messages[winner])] = source
                                displaced.update((id(messages[j]), proofs[j]) for j in holders if j != winner)
                                # The recorded source is only a hint when a live message also claims it.
                                source = proofs[i]
                                if (not entry or entry.kind != "carrier"
                                        or entry.suffix_length != len(remainder.strip().encode("utf-8"))):
                                    return None
                        heads[i] = source
                        if source <= frontier:
                            candidates[i] = {source}
                        else:
                            candidates.pop(i, None)
                        continue
                if (remainder is not None and i in candidates and entry and entry.kind == "carrier"
                        and entry.suffix_length == len(remainder.strip().encode("utf-8"))):  # nothing was added to our row
                    heads[i] = max(candidates[i])  # by text: every stored row it can be lies at or below the frontier
                    continue
            candidates.pop(i, None)
            break
        return heads, owners, displaced

    def _aside_own_rows(self, message, uid_sid: int | None = None) -> set[int]:
        """Rows named by a resolved host ID or by a known session timestamp. An empty set means neither did."""
        if uid_sid is not None:
            return {uid_sid}
        stamp = _normalize_observed_at(message.get("timestamp"))
        if stamp is None:
            return set()
        rows = self._store.find_rows_by_observed_at(
            self._conversation_id, [self._session_id], [stamp], ensure_schema=False,
        )
        return {row["store_id"] for row in rows}

    def _aside_claim_row(self, message, possible):
        """One independently identified row, with no contradictory host stamp."""
        if not possible or len(possible) != 1:
            return None
        sid = next(iter(possible))
        if not message.get("message_uid"):
            own_rows = self._aside_own_rows(message)
            if own_rows and sid not in own_rows:
                return None
        return sid

    def _aside_stored_copy(self, message, sid):
        """Whether stored row ``sid`` is a copy of this message: its own stamp, role and content."""
        stamp = _normalize_observed_at(message.get("timestamp"))
        if stamp is None:
            return False
        stored = self._store.get(sid)
        return bool(stored and stored.get("observed_at") == stamp and stored.get("role") == message.get("role")
                    and stored.get("content") == normalize_content_value(message.get("content")))

    def _ordered_aside_sources(self, messages, resolved, leading, tail):
        """All in-order matches between neighbours with a proven position."""
        occurrences = defaultdict(list)
        heads = next((i for i in range(leading, tail)
                      if not has_head_copy_shape(text_content_for_pattern_matching(messages[i].get("content")))), tail)
        for i, row in enumerate(messages):
            # The user's text behind our summary is matched on its own. An id on that row names the glued row, not the text.
            carried = self._generated_context_carrier_remainder(row) if leading <= i < heads and i not in resolved else None
            if (i < leading or row.get("message_uid") and carried is None or row.get("_absorbed_message_uids")
                    or row.get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER):
                continue
            identity = self._message_replay_identity(
                row if carried is None else {"role": "user", "content": carried}, strip_carrier=False)
            if not _has_lossy_redacted_identity(identity):
                occurrences[identity, _steer_blocks(row)].append(i)
        if not any(indices[0] < tail for indices in occurrences.values()):
            return {}

        # Bound the read, including the uncovered side of the frontier. A truncated
        # search cannot rule out a later equal occurrence.
        limit = _SCAN_LIMIT * _SCAN_EXTEND
        stored = []
        for source, low, high in [(self._session_id, 0, None), *self._load_compression_carry_ranges()]:
            stored.extend(self._store.get_range(
                source, start_id=low + 1, end_id=high, limit=limit - len(stored) + 1,
                conversation_id=self._conversation_id, include_blank_conversation=True,
            ))
            if len(stored) > limit:
                return {}
        self._load_host_rewrite_overrides(stored)
        fixed = {i: row["store_id"] for i, row in resolved.items()}
        placed = set(fixed.values())
        matches = defaultdict(set)
        for row in stored:
            if row["store_id"] not in placed:
                blocks = _steer_blocks(row)
                forms = {(form, blocks) for form in self._stored_row_forms(row)} & occurrences.keys()
                if len(forms) > 1:
                    return {}  # One stored occurrence cannot prove two different live forms.
                for identity in forms:
                    matches[identity].add(row["store_id"])
        for identity, indices in occurrences.items():
            if len(indices) == len(matches[identity]) == 1:
                fixed[indices[0]] = next(iter(matches[identity]))
        anchors = sorted(fixed)
        if any(fixed[left] >= fixed[right] for left, right in zip(anchors, anchors[1:])):
            return {}

        possible = {}
        for identity, indices in occurrences.items():
            brackets = defaultdict(list)
            for i in indices:
                if i in fixed:
                    if i < tail:
                        possible[i] = {fixed[i]}
                else:
                    brackets[bisect_right(anchors, i)].append(i)
            for pos, group in brackets.items():
                low = fixed[anchors[pos - 1]] if pos else 0
                high = fixed[anchors[pos]] if pos < len(anchors) else float("inf")
                choices = {sid for sid in matches[identity] if low < sid < high}
                if len(choices) >= len(group):
                    possible.update((i, choices) for i in group if i < tail)
        return possible

    def _aside_summary_coverage(self, nodes, ids):
        return complete_summary_coverage(
            self._store.connection, list(nodes), list(ids),
            conversation_id=self._conversation_id, session_id=self._session_id,
        )[1] if nodes and ids else set()

    def _drop_uid_covered_live_rows(self, messages):
        if not uid_recognition_enabled(self):
            return messages
        resolved = self._host_uid_resolve(messages)
        frontier = self._store_complete_frontier()
        folded = self._load_folded_tail_lineage(messages)
        keep = {(self._load_retained_user_anchor_row() or {}).get("store_id"), folded[1]["store_id"] if folded else None}
        leading, tail = self._leading_anchor_count(messages), self._fresh_tail_start(messages)
        candidates = {i: row["store_id"] for i, row in resolved.items()
                      if row["store_id"] <= frontier and row["store_id"] not in keep and leading <= i < tail}
        covered = self._store_complete_node_covered(set(candidates.values()))
        drop = {i for i, sid in candidates.items() if sid in covered}
        owners, groups = {}, {}
        for i, message in enumerate(messages):
            role = message.get("role")
            if role in ("user", "system"):
                owners.clear()
            elif role == "assistant" and (calls := {_tool_call_id(call) for call in message.get("tool_calls") or ()} - {""}):
                groups[i] = {i}
                owners.update((call_id, i) for call_id in calls)
            elif role == "tool" and (owner := owners.get(str(message.get("tool_call_id") or "").strip())) is not None:
                groups[owner].add(i)
        drop.difference_update(*(group for group in groups.values() if not group <= drop))
        scope = _UID_DROP_INPUT.get()
        owned = scope is not None and scope.owner is self
        if owned and not scope.matches_binding():
            return messages
        if drop:
            self._compress_host_rows_consumed += len(drop)
            if owned:
                scope.removed.update((id(messages[i]), (candidates[i], True, False)) for i in drop)
        scaffold = {i for i in range(leading, tail) if i not in resolved
                    and self._host_uid_whole_scaffold(messages[i], allow_task_list=False)}
        if owned:
            scope.scaffold_ids.update(id(messages[i]) for i in scaffold)
        drop.update(scaffold)
        return [m for i, m in enumerate(messages) if i not in drop] if drop else messages

    def _guard_uid_covered_drop(self, result):
        scope = _UID_DROP_INPUT.get()
        if (scope is None or scope.owner is not self or not scope.matches_binding()
                or not (scope.uid_trimmed or scope.removed)):
            return result
        present = Counter((str(row.get("message_uid") or ""), _emission_identity(row)) for row in result)
        present_ids = {id(row) for row in result}
        for row in result:
            absorbed = row.get("_absorbed_message_uids") or ()
            if len(absorbed) == 1 and (remainder := self._generated_context_carrier_remainder(row)) is not None:
                present[(str(absorbed[0]), _emission_identity(row, content=remainder))] += 1
        system = result[0].get("content") if result and result[0].get("role") == "system" else None
        missing, nodes = [], set()
        # Match surviving objects before falling back to emitted identity, so an equal
        # retained occurrence cannot stand in for a different recorded occurrence.
        for row in sorted(scope.before, key=lambda row: id(row) not in present_ids):
            key = str(row.get("message_uid") or ""), _emission_identity(row)
            if present[key]:
                present[key] -= 1
            elif row.get("role") == "system" and system == self._append_lcm_note_to_content(row.get("content")):
                continue
            elif id(row) in scope.removed or id(row) not in scope.scaffold_ids:
                missing.append(row)
        if not missing or not scope.matches_binding():
            return result
        for row in result:
            content = row.get("content")
            if row.get("role") in {"user", "assistant"} and isinstance(content, str):
                for header in self._LCM_SUMMARY_PART_HEADER_RE.finditer(content):
                    nodes.update(self._verified_lcm_summary_prefix(content[header.start():])[1])
        covered = {sid for node in nodes for sid in self._dag.source_message_ids(node, limit=2**63 - 1)}
        other = [row for row in missing if id(row) not in scope.removed]
        uid_rows = [row for row in missing if id(row) in scope.removed and scope.removed[id(row)][1]]
        resolved = {id(uid_rows[i]): row["store_id"] for i, row in self._host_uid_resolve(uid_rows).items()}
        failing = 0
        for row in missing:
            if (record := scope.removed.get(id(row))) is not None:
                sid, check_uid, exempt = record
                failing += not exempt and (sid not in covered or (check_uid and resolved.get(id(row)) != sid))
        unproven = len(other) - sum(row["store_id"] in covered for row in self._host_uid_resolve(other).values())
        if failing or unproven:
            logger.info("LCM UID covered drop: recorded=%d recorded_failing=%d other_missing=%d other_unproven=%d",
                        len(scope.removed), failing, len(other), unproven)
        if not failing:
            return result
        restored = self._sanitize_active_context_messages(scope.before, insert_missing_tool_stubs=False)
        if not scope.matches_binding():
            return result
        self._compress_host_rows_consumed = 0
        self._ingest_cursor = len(restored)
        return restored

    def _store_complete_messages(self, rows) -> list:
        """Hidden rows as summarizer input through the ingest replay protections (quarantine,
        redaction). Tool calls stay data: the summarizer reads them, nothing replays them."""
        messages = [self._store.to_openai_msg(row) for row in rows]
        messages = quarantine_suspicious_assistant_messages(
            messages, config=self._config, hermes_home=self._hermes_home, session_id=self._session_id,
            externalize=[False] * len(messages),
        )
        return self._redact_active_replay_messages(messages)

    def _store_complete_placeholder_twins(self, conn, rows):
        try:
            return self._store_complete_placeholder_twins_query(conn, rows)
        except Exception:
            logger.debug("LCM UID twin lookup unavailable", exc_info=True)
            return {}

    def _store_complete_placeholder_twins_query(self, conn, rows):
        if not uid_recognition_enabled(self):
            return {}
        conversation = {"", str(self._conversation_id or "")}
        copies = {row["store_id"]: row for row in rows
                  if row.get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER
                  and row.get("session_id") == self._session_id
                  and str(row.get("conversation_id") or "").strip() in conversation}
        if not copies or not (lineage := self._host_uid_lineage_key()[0]) or not conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='host_uid_bindings'"
        ).fetchone():
            return {}
        twins = {}
        for copy_id, *values in conn.execute(
            "SELECT version.store_id, source.store_id, source.session_id, source.conversation_id, "
            "source.role, source.content, source.tool_call_id, source.tool_name "
            "FROM host_uid_bindings AS version JOIN host_uid_bindings AS canonical USING(lineage_key, uid) "
            "JOIN messages AS source ON source.store_id=canonical.store_id "
            "WHERE version.store_id IN (SELECT value FROM json_each(?)) AND version.lineage_key=? "
            "AND version.kind='version' AND canonical.kind='canonical' AND source.store_id<version.store_id "
            "AND source.session_id=? ORDER BY source.store_id",
            (json.dumps(list(copies)), lineage, self._session_id),
        ):
            source = dict(zip(("store_id", "session_id", "conversation_id", "role", "content",
                               "tool_call_id", "tool_name"), values))
            if (str(source["conversation_id"] or "").strip() in conversation
                    and self._uid_placeholder_source(copies[copy_id], source)):
                twins.setdefault(copy_id, []).append(source["store_id"])
        return twins

    def _store_complete_copy_twins(self, rows, carry, placeholder_twins=None) -> tuple[dict, set]:
        """One bounded batched read, keyed by exact stored columns, not normalized replay identity.
        Only hidden callers may use these candidates; coverage still requires a node or THIS leaf.
        Extending a tool-group scan reuses the lookup: misses safely remain summarizer input."""
        if not rows:
            return {}, set()
        ids = [int(row["store_id"]) for row in rows]
        first = min(ids)
        try:
            found = self._store.connection.execute(
                "SELECT store_id, session_id, conversation_id, role, content, tool_call_id, tool_calls, tool_name "
                "FROM messages WHERE store_id IN (SELECT value FROM json_each(?)) "
                "OR (store_id > ? AND store_id < ?) ORDER BY store_id",
                (str(ids), max(0, first - _COPY_WINDOW), first),
            ).fetchall()
        except Exception:
            logger.debug("LCM copy lookup unavailable", exc_info=True)
            return {}, set()
        owned = [row for row in found if self._identity_anchor_owned(
            {"store_id": row[0], "session_id": row[1]}, carry)
            and str(row[2] or "").strip() in {"", str(self._conversation_id or "")}]
        owned_ids = [int(row[0]) for row in owned]
        lineage, _reason = self._host_uid_lineage_key()
        bound, canonical, composite = {}, {}, set()
        # #1146 r2: absent uid bindings prove E2 copies only while the shadow writer runs.
        if lineage and host_message_uid_mode() != "off":
            try:
                bound = self._store.host_uid_uids_of_stores(lineage, owned_ids)
                canonical = self._store.host_uid_uids_of_stores(lineage, owned_ids, kinds=("canonical",), require_disagree=True)
                composite = {int(r["related_store_id"]) for r in self._store.get_message_relations(owned_ids, "composite", related=True)}
            except Exception:  # optional uid evidence unavailable: E2 is false, never a guessed binding
                bound, canonical, lineage = {}, {}, None
                logger.debug("LCM copy uid evidence unavailable", exc_info=True)
        by_key, twins = {}, {}
        stored = {int(row["store_id"]): row for row in rows}
        for raw in owned:
            sid, key = int(raw[0]), tuple(raw[3:])
            row = stored.get(sid)
            if row and by_key.get(key) and not _has_lossy_redacted_identity(self._message_replay_identity(row, strip_carrier=False)):
                e1 = (row.get("role") == "assistant" and any(_tool_call_id(call) for call in (row.get("tool_calls") or []))
                      or row.get("role") == "tool" and bool(str(row.get("tool_call_id") or "").strip()))
                # #1146 r3: never E2 for user rows; the host may ingest the current turn before it mints its uid.
                # Disclosed residual: an assistant row left unbound by a failed shadow write and also hidden can be excluded; its bytes stay summarized through the twin.
                matches = [t for t in by_key.get(key, ()) if (e1 and not bound.get(sid)) or (row.get("role") != "user" and canonical.get(t) and not bound.get(sid) and sid not in composite)]
                if matches:
                    twins[sid] = matches
            by_key.setdefault(key, []).append(sid)
        if lineage and uid_recognition_enabled(self):
            try:
                if placeholder_twins is None:
                    placeholder_twins = self._store_complete_placeholder_twins(self._store.connection, rows)
                twins.update(placeholder_twins)
                sources = self._store_complete_uid_copy_sources(lineage, carry)
                raw_columns = {int(raw[0]): raw[3:] for raw in owned}
                for sid in stored.keys() & raw_columns.keys():
                    row = stored[sid]
                    if not bound.get(sid) and sid not in composite:
                        for twin in sources.get(self._uid_copy_key(row), ()):
                            if twin["store_id"] < sid and self._uid_copy_identity_matches(row, twin, raw_columns[sid] == twin["_uid_copy_raw"]):
                                twins.setdefault(sid, []).append(twin["store_id"])
            except Exception:
                logger.debug("LCM UID twin lookup unavailable", exc_info=True)
        covered = self._store_complete_node_covered({t for matches in twins.values() for t in matches})
        return twins, covered

    @staticmethod
    def _uid_copy_key(row):
        if row.get("role") == "tool" and str(row.get("tool_call_id") or "").strip():
            return "tool", row["tool_call_id"]
        if row.get("role") == "assistant" and row.get("tool_calls"):
            ids = frozenset(_tool_call_id(call) for call in row["tool_calls"])
            if "" not in ids:
                return "assistant", ids

    def _uid_copy_identity_matches(self, row, twin, exact=False):
        identity = self._message_replay_identity(row, stored_row=True, strip_carrier=False)
        return not _has_lossy_redacted_identity(identity) and (exact or (
            row.get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER and identity in self._stored_row_forms(twin)))

    def _store_complete_uid_copy_sources(self, lineage, carry):
        if not uid_recognition_enabled(self):
            return {}
        cache = _UID_COPY_SOURCES.get()
        key = (id(self._store), self._session_id, lineage, tuple(carry))
        if cache is not None and key in cache:
            return cache[key]
        by_key = {}
        if not self._store._host_uid_table_exists():
            return by_key
        owners = sorted({self._session_id, *(source for source, _, _ in carry)})
        rows = self._store.connection.execute(
            f"SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages WHERE session_id IN (SELECT value FROM json_each(?)) "
            "AND (role='assistant' AND tool_calls IS NOT NULL OR role='tool' AND tool_call_id IS NOT NULL) "
            "AND EXISTS(SELECT 1 FROM host_uid_bindings AS binding "
            "WHERE binding.store_id=messages.store_id AND lineage_key=? AND kind IN ('canonical', 'version')) "
            "ORDER BY store_id", (json.dumps(owners), lineage),
        )
        conversation = {"", str(self._conversation_id or "")}
        for raw in rows:
            row = self._store._row_to_dict(raw)
            if (self._identity_anchor_owned(row, carry) and str(row.get("conversation_id") or "").strip() in conversation
                    and (tool_key := self._uid_copy_key(row))):
                row["_uid_copy_raw"] = raw[3:8]
                by_key.setdefault(tool_key, []).append(row)
        if cache is not None:
            cache[key] = by_key
        return by_key

    def _store_complete_uid_copy_publication_match(self, conn, raw, twin):
        if not uid_recognition_enabled(self):
            return False
        lineage = self._host_uid_lineage_key()[0]
        if not lineage or not conn.execute(
            "SELECT 1 FROM host_uid_bindings WHERE lineage_key=? AND store_id=? AND kind IN ('canonical', 'version')",
            (lineage, twin[0]),
        ).fetchone():
            return False
        names = ("store_id", "session_id", "conversation_id", "content", "role", "tool_call_id", "tool_calls", "tool_name")
        copy, source = (dict(zip(names, entry)) for entry in (raw, twin))
        if source["store_id"] in self._store_complete_placeholder_twins(conn, (copy,)).get(copy["store_id"], ()):
            return True
        for row in (copy, source):
            row["tool_calls"] = json.loads(row["tool_calls"]) if row["tool_calls"] else None
        key = self._uid_copy_key(copy)
        return bool(key and key == self._uid_copy_key(source) and self._uid_copy_identity_matches(copy, source))

    def _hidden_backlog_label(self) -> int | str | None:
        """#597: None means not evaluated; a capped empty scan cannot prove zero backlog."""
        result = self._last_hidden_backlog
        if result is None:
            return None
        if not result.truncated:
            return result.rows
        return f"{result.rows}+" if result.rows else "unknown"

    def _hidden_backlog_status(self) -> dict:
        label = self._hidden_backlog_label()
        return {"hidden_rows": label} if label is not None else {}

    def _store_complete_backlog(self, working, leading: int, copy_lookup_out=None, *, full_map=None) -> HiddenBacklog:
        """#581: no host raw chunk, but owned rows the view does not show wait above the frontier and
        below the first retained row: a hidden-only leaf is scheduled instead of a no-op."""
        self._last_hidden_backlog = HiddenBacklog(0, False)
        if not identity_anchor_enabled() or not self._session_id or not self._conversation_id:
            return self._last_hidden_backlog
        if full_map is None:
            full_map = self._get_store_id_map_for_messages(working[leading:])
        frontier = self._store_complete_frontier()
        mapped = set(full_map.values()) | set(self._get_store_ids_for_messages(working[:leading]) if leading else ())
        end = min((store_id - 1 for store_id in mapped if store_id > frontier), default=None)
        if end is not None and end <= frontier:
            return self._last_hidden_backlog
        carry = self._load_compression_carry_ranges()
        rows, truncated = self._store_complete_owned_rows(frontier, end, carry)
        loose = [int(row["store_id"]) for row in rows if int(row["store_id"]) not in mapped and row.get("role") != "system"
                 and not self._matches_ignore_message_patterns(row, stored_row=True)]
        placeholder_twins = self._store_complete_placeholder_twins(self._store.connection, rows)
        twins, twin_covered = {}, set()
        if loose:
            twins, twin_covered = (self._store_complete_copy_twins(rows, carry, placeholder_twins)
                                   if placeholder_twins else self._store_complete_copy_twins(rows, carry))
        if copy_lookup_out is not None:
            copy_lookup_out.append((twins, twin_covered))  # this leaf reuses the scheduler's bounded lookup
        # No current leaf yet: only node-covered twins prove a drained backlog. Retained unmapped
        # occurrences are never subtracted (the walk will block them).
        from .identity_anchor import _match_occurrences
        not_shown = placeholder_twins.keys() | getattr(full_map, "held", {}).keys()
        candidates = [row for row in rows if int(row["store_id"]) in loose and int(row["store_id"]) not in not_shown]
        occurrences = [(i, self._message_replay_identity(m, strip_carrier=False))
                       for i, m in enumerate(working) if id(m) not in full_map]
        self._load_host_rewrite_overrides(candidates)
        blocked = set(_match_occurrences(candidates, self._stored_row_forms, occurrences)) if occurrences else set()
        copies = {sid for sid, matches in twins.items() if not truncated and sid not in blocked and any(t in twin_covered for t in matches)}
        result = self._last_hidden_backlog = HiddenBacklog(
            len(set(loose) - self._store_complete_node_covered(loose) - copies), truncated)
        if result:
            self._compress_run.store_ids_by_message_id = full_map
        elif truncated:
            key = self._hold_conversation_key()
            if key not in self._hidden_backlog_unknown_warned:
                self._hidden_backlog_unknown_warned.add(key)
                last = max((int(row["store_id"]) for row in rows), default=frontier)
                logger.warning("LCM hidden backlog conversation=%s frontier=%d last_store_id=%d: backlog beyond "
                               "that point is unknown; pass scheduled as drained", key, frontier, last)
        return result

    def _store_complete_input(self, chunk, claims, full_map, view, raw_chunk, frontier, carry, budget,
                              accounted_ids=(), scale: int = 1, scanned=None, copy_lookup=None,
                              escape_retained: bool = False, allow_retained_escape: bool = False,
                              lift_allowed: bool = True, prefix_retry: bool = True,
                              retry_allowed: Optional[bool] = None, retry_budget: Optional[int] = None, *,
                              prepared_end: Optional[int] = None, fresh_tail_start: Optional[int] = None,
                              hidden_budget: Optional[int] = None) -> Optional[list]:
        """``[(input_row, [store_id, ...]), ...]`` in walk order (when the host reordered the leaf,
        ``_store_complete_order`` holds each input row's store-order rank); ``[]`` when the leaf cannot start
        (a retained occurrence, no source rows, or a contiguity cut); None: today's input."""
        from .identity_anchor import _match_occurrences

        self._store_complete_excluded, self._store_complete_cut = [], False
        self._store_complete_copy_exclusion_proofs = {}
        self._store_complete_blocked = None  # #1162: (store_id, role, kind, chunk head position) of a [] return
        self._store_complete_empty_reason = ""
        self._store_complete_escaped = []
        self._store_complete_order = {}  # #2007: id(input row) -> store-order rank, set only for a host-reordered leaf
        recognize = uid_recognition_enabled(self)
        if recognize:
            self._store_complete_substitutes = {}
        given_claims = claims
        retry_allowed = (allow_retained_escape and not escape_retained) if retry_allowed is None else retry_allowed
        retry_budget = budget if retry_budget is None else retry_budget
        in_chunk = {id(message) for message in chunk}
        claims = {key: list(ids) for key, ids in claims.items()}
        # Rows this pass accounts for elsewhere: its exclusions (anchors, scaffold, committed replay)
        # and the dependent replies inside the raw chunk, which the consumed prefix covers.
        passive = set(accounted_ids) | {full_map[id(m)] for m in raw_chunk if id(m) in full_map and id(m) not in in_chunk}
        taken = {full_map[id(m)] for m in chunk if id(m) in full_map} | {s for ids in claims.values() for s in ids}
        top = max(taken, default=0)
        end = top - 1 if top > frontier else min(  # no host row: hidden backlog below the first retained row
            (store_id - 1 for store_id in set(full_map.values()) - passive
             if store_id > frontier and not escape_retained), default=None)
        stop = prepared_end
        if prepared_end is not None:
            if fresh_tail_start is not None:
                stop = min((full_map[id(m)] - 1 for m in view[fresh_tail_start:]
                            if frontier < full_map.get(id(m), 0) <= prepared_end), default=prepared_end)
            # A prepared slice may narrow the host prefix's scan, never extend it.
            end = stop if end is None else min(end, stop)
        rows, truncated = scanned if scanned is not None else (
            self._store_complete_owned_rows(frontier, end, carry, scale, passive)
            if end is None or end > frontier else ([], False))
        loose = [row for row in rows if int(row["store_id"]) not in
                 taken | passive | (set() if escape_retained else set(full_map.values()))]
        ignored = {int(row["store_id"]) for row in loose if self._matches_ignore_message_patterns(row, stored_row=True)}
        covered = self._store_complete_node_covered([int(row["store_id"]) for row in loose if int(row["store_id"]) not in ignored])
        candidates = [row for row in loose if int(row["store_id"]) not in ignored | covered]
        placeholder_twins = self._store_complete_placeholder_twins(self._store.connection, rows)
        not_shown = placeholder_twins.keys() | getattr(full_map, "held", {}).keys()
        matchable = [row for row in candidates if int(row["store_id"]) not in not_shown] if not_shown else candidates
        occurrences = [(idx, self._message_replay_identity(message, strip_carrier=False))
                       for idx, message in enumerate(view) if id(message) not in full_map and not claims.get(id(message))]
        self._load_host_rewrite_overrides(matchable)
        shown = _match_occurrences(matchable, self._stored_row_forms, occurrences) if occurrences else {}
        blocked = set()

        def retained_kind(store_id):
            shown = store_id in blocked or (legacy_id := getattr(full_map, "legacy_id", None)) and not any(
                legacy_id(id(message)) == store_id for message in view)
            return "shown" if shown else "mapped"

        escaped = {int(row["store_id"]): retained_kind(int(row["store_id"])) for row in matchable
                   if escape_retained and int(row["store_id"]) in full_map.values()}
        for store_id, idx in shown.items():
            if id(view[idx]) in in_chunk:  # the chunk row's own text is this stored occurrence
                claims.setdefault(id(view[idx]), []).append(store_id)
                taken.add(store_id)
            elif escape_retained and not (
                prepared_end is not None and fresh_tail_start is not None and idx >= fresh_tail_start
            ):
                escaped[store_id] = "shown"
            else:  # a retained occurrence: never hidden, the leaf ends before it
                blocked.add(store_id)
        hidden = [row for row in candidates if int(row["store_id"]) not in taken | blocked]
        if copy_lookup is None and hidden:
            copy_lookup = (self._store_complete_copy_twins(rows, carry, placeholder_twins)
                           if placeholder_twins else self._store_complete_copy_twins(rows, carry))
        twins, twin_covered = copy_lookup if copy_lookup is not None else ({}, set())
        copy_proofs, admitted, group_twins = {}, set(), {}
        text = dict(zip((int(row["store_id"]) for row in hidden), self._store_complete_messages(hidden)))
        substitutes = {}
        if recognize:
            pruned = [m for m in chunk if id(m) in full_map and m.get("role") == "tool"
                      and m.get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER]
            if pruned:
                by_id = {row["store_id"]: row for row in rows}
                by_id.update(self._store.get_batch(sorted({full_map[id(m)] for m in pruned} - by_id.keys())))
                sources = [(m, source) for m in pruned
                           if (source := self._uid_placeholder_source(m, by_id.get(full_map[id(m)])))]
                substitutes = dict(zip((id(m) for m, _ in sources),
                                       self._store_complete_messages([source for _, source in sources])))

        def ids_of(message, ids) -> list:
            return list(ids) + ([full_map[id(message)]] if id(message) in full_map else [])

        stamped = getattr(self._config, "summary_input_stamps", False) and self._stamp_budget_enabled()
        cost = None
        if stamped and prepared_end is None:
            direct = {id(message): full_map.get(id(message)) for message in chunk}
            direct.update((id(message), sid) for sid, message in text.items())
            cost = self._stamped_budget_cost(direct, claims)
            if cost is None:
                stamped = False
                budget = max(budget, int(self._config.leaf_chunk_tokens))

        def lifted_budget():
            cap = self._context_aware_leaf_cap()
            if cap is not None and stamped:
                cache = self._active_leaf_budget_cache()
                cap = stamped_leaf_transcript_cap(
                    self._config, cap, focus_topic=cache.focus_topic if cache is not None else None,
                )
            return cap or max(budget, 1) * _SCAN_EXTEND

        def position(message, ids=None) -> int:
            return max(ids_of(message, claims.get(id(message), ()) if ids is None else ids), default=0)

        def calls(messages):
            return {_tool_call_id(call) for m in messages for call in m.get("tool_calls") or ()} - {""}

        def results(messages):
            return {str(m.get("tool_call_id") or "").strip() for m in messages if m.get("role") == "tool"} - {""}

        def caller_ids(message) -> set:
            return calls([message]) if message.get("role") == "assistant" else set()

        def tool_id(message) -> str:
            return str(message.get("tool_call_id") or "").strip() if message.get("role") == "tool" else ""

        retained = ([text[sid] for sid in escaped if sid in text] +
                    [m for m in view if id(m) not in in_chunk]) if escape_retained else []
        cross = (calls(chunk) & results(retained)) | (calls(retained) & results(chunk))
        group_cut = min((sid for sid, m in [*[(int(r["store_id"]), r) for r in rows],
                                           *[(position(m), m) for m in chunk]]
                         if sid > frontier and (calls([m]) & cross or results([m]) & cross)), default=None)

        if hidden_budget is not None and (run := self._foreground_call_budget()) is not None:
            now = time.monotonic()
            deadline = run.usable_deadline
            call_seconds = _THRESHOLD_FULL_SWEEP_MIN_CALL_SECONDS
            if run.progress:
                call_seconds = run.estimate(self._primary_summary_route())
                if run.soft > 0:
                    deadline = min(deadline, run.t0 + run.soft)
            left = deadline - now
            # The common scan is already paid for. When the usual call still fits but another
            # walk may not, finish this walk at the usual limit. Use elapsed pass time to
            # reserve for a repeat scan, including the attribution work before this walk.
            if call_seconds <= left < call_seconds + (now - run.t0):
                hidden_budget = None

        out, used, excluded, dependent, index = [], 0, [], False, 0
        group: list = []  # the open tool group: [call ids, its index in out, used before it, answered ids]
        has_shown = False
        stamp_charges = [] if cost is not None and hidden_budget is not None else None
        larger_from = None  # index of the first row that only fit under the larger limit

        def take(message, ids, *, shown_row=False) -> bool:  # cut at a group boundary after the first source
            nonlocal used, group, has_shown, larger_from
            charged = substitutes.get(id(message))
            if charged is None:
                remainder = self._generated_context_carrier_remainder(message) if recognize else None
                charged = message if remainder is None else {**message, "content": remainder}
            tokens = count_message_tokens(charged) if cost is None else cost(message, charged)
            # #3081: a leaf may be larger as long as it holds only rows that the host no longer shows
            limit = budget if hidden_budget is None or shown_row or has_shown else max(budget, hidden_budget)
            answers = message.get("role") == "tool" and group and \
                str(message.get("tool_call_id") or "").strip() in group[0]
            if message.get("role") != "tool":
                group = []
                if prepared_end is None and used + tokens > budget and any(ids_of(m, i) for m, i in out):
                    if used + tokens > limit:
                        return False
                    if larger_from is None:
                        larger_from = len(out)
                if message.get("tool_calls"):
                    group = [{_tool_call_id(call) for call in message["tool_calls"]}, len(out), used, set()]
            elif (prepared_end is None and answers and used + tokens > budget
                  and any(ids_of(m, i) for m, i in out[:group[1]])):
                if used + tokens > limit:
                    # R6-5: a group is admitted whole or not at all, as _select_oldest_leaf_chunk and
                    # tool_group_safe_end admit it: its results cross the budget and the leaf already
                    # covers a stored row, so the leaf ends before the call (a first group is admitted whole).
                    del out[group[1]:]
                    admitted.intersection_update(s for m, i in out for s in ids_of(m, i))
                    used, group = group[2], []
                    return False
                if larger_from is None:
                    larger_from = len(out)
            elif shown_row and not has_shown and not answers and hidden_budget is not None and hidden_budget > budget and used > budget:
                return False
            if answers:
                group[3].add(str(message.get("tool_call_id") or "").strip())
            out.append((message, ids))
            if stamp_charges is not None:
                stamp_charges.append(tokens)
            has_shown = has_shown or shown_row
            admitted.update(ids_of(message, ids))
            used += tokens
            return True

        def emit_chunk(limit) -> bool:
            nonlocal index, dependent
            while index < len(chunk) and (limit is None or position(chunk[index]) < limit):
                # The prepared scan cap limits rehydration, not host attribution.
                if group_cut is not None and position(chunk[index]) >= group_cut:
                    return False  # I9: no host half of an escaped tool group is consumed
                if not take(chunk[index], claims.get(id(chunk[index]), []), shown_row=True):
                    return False
                dependent = dependent and chunk[index].get("role") not in ("user", "system")
                index += 1
            return True

        complete = True
        for row_index, row in enumerate(rows):
            store_id, role = int(row["store_id"]), row.get("role")
            if group_cut is not None and store_id >= group_cut:
                complete = False
                break
            if not emit_chunk(store_id):
                complete = False
                break
            if store_id in ignored:  # as compaction.py: an ignored row of any role makes the next replies dependent
                dependent = True
                continue
            if store_id in taken or store_id in passive:
                dependent = dependent and role not in ("user", "system")
                continue
            if store_id in covered or role == "system" or (dependent and role in ("assistant", "tool")):
                excluded.append(store_id)  # a skipped prompt still ends a dependent run (compaction.py:1524)
                dependent = dependent and role not in ("user", "system")
                continue
            twin = next((t for t in twins.get(store_id, ()) if t in twin_covered or t in admitted), None)
            if store_id in text and role == "assistant" and row.get("tool_calls"):
                # #1154: decide copy exclusion once for the caller and its whole tool group.
                call_ids = {_tool_call_id(call) for call in row["tool_calls"]}
                members, group_dependent = [store_id], False
                for result in rows[row_index + 1:]:
                    if result.get("role") != "tool":
                        break
                    sid = int(result["store_id"])
                    if sid in ignored:
                        group_dependent = True
                    if (str(result.get("tool_call_id") or "").strip() in call_ids
                            and sid not in taken | passive | covered | ignored and not group_dependent):
                        members.append(sid)
                choices = {sid: next((t for t in twins.get(sid, ())
                                      if t in twin_covered or t in admitted), None) for sid in members}
                can_exclude = all(sid in text and choices[sid] is not None for sid in members)
                group_twins.update({sid: choices[sid] if can_exclude else None for sid in members})
            if store_id in group_twins:
                twin = group_twins[store_id]
            if store_id in text and twin is not None:
                copy_proofs[store_id] = twin
                excluded.append(store_id)
                if role == "assistant" and row.get("tool_calls"):
                    group = []
                dependent = dependent and role not in ("user", "system")
                continue
            if store_id not in text or not take(text[store_id], [store_id], shown_row=store_id in escaped):
                if store_id not in text:  # #1162: shown by an unmapped view occurrence, or mapped by a view row
                    self._store_complete_blocked = (store_id, role, retained_kind(store_id),
                                                    position(chunk[0]) if chunk else 0)
                complete = False
                break
            dependent = dependent and role not in ("user", "system")
        if complete and not truncated:
            complete = emit_chunk(None)
        elif complete and group and group[0] - group[3]:
            # B-GROUP-1: the scan stopped at _SCAN_LIMIT inside a tool group (a result not read): as R6-5,
            # the leaf ends before the call; the next leaf starts at it.
            if any(ids_of(m, i) for m, i in out[:group[1]]):
                del out[group[1]:]
                complete = False
            elif scale == 1:  # a first group is never deferred: one bounded larger scan reads its results
                call = min(ids_of(*out[group[1]]), default=frontier + 1)
                extended, truncated = self._store_complete_owned_rows(max(frontier, call - 1), end, carry, _SCAN_EXTEND)
                scanned = ([row for row in rows if int(row["store_id"]) < call] + extended, truncated)
                return self._store_complete_input(chunk, given_claims, full_map, view, raw_chunk, frontier, carry,
                                                  budget, accounted_ids, scale=_SCAN_EXTEND, scanned=scanned,
                                                  copy_lookup=copy_lookup, escape_retained=escape_retained,
                                                  allow_retained_escape=allow_retained_escape,
                                                  lift_allowed=lift_allowed, prefix_retry=prefix_retry,
                                                  retry_allowed=retry_allowed, retry_budget=retry_budget,
                                                  prepared_end=prepared_end, fresh_tail_start=fresh_tail_start,
                                                  hidden_budget=hidden_budget)
            else:  # the documented oversized-group exception: admitted as read
                logger.warning("LCM store-complete leaf: a first tool group is still open after a %d-row scan; "
                               "admitted as read (frontier=%d)", _SCAN_LIMIT * scale, frontier)
        # Contiguity: every owned row up to the leaf's last row is accounted for, else the leaf ends
        # before the first one that is not (a chunk row the budget cut, a claim left behind).
        def pending_caller():
            skipped = set(excluded) | covered | passive | ignored
            caller_positions, skipped_answers, stored_answers = {}, {}, {}
            # A mapped caller in the live view can bound a result beyond the scan.
            for message, sid in ([(row, int(row["store_id"])) for row in rows]
                                 + [(m, position(m)) for m in view]):
                if sid and sid not in skipped:
                    for call_id in caller_ids(message):
                        caller_positions.setdefault(call_id, set()).add(sid)
            caller_positions = {call_id: sorted(positions) for call_id, positions in caller_positions.items()}
            for row in rows:
                if call_id := tool_id(row):
                    sid = int(row["store_id"])
                    if sid in skipped:
                        skipped_answers.setdefault(call_id, []).append(sid)
                    stored_answers.setdefault(call_id, []).append(sid)
            emitted = {id(message) for message, _ids in out}
            waiting, live_callers = {}, {}
            for message in chunk:
                for call_id in caller_ids(message):
                    live_callers[call_id] = position(message), id(message)
                if id(message) not in emitted and (call_id := tool_id(message)):
                    waiting.setdefault(call_id, []).append((position(message), *live_callers.get(call_id, (None, None))))

            def has_answer(positions, at, end):
                index = bisect_right(positions, at)
                return index < len(positions) and positions[index] < end

            answered, pending = set(), None
            for i in range(len(out) - 1, -1, -1):
                message, ids = out[i]
                if call_id := tool_id(message):
                    answered.add(call_id)
                elif opens := caller_ids(message):
                    at = position(message, ids)
                    count = 0
                    for call_id in opens - answered:
                        positions = caller_positions.get(call_id, ())
                        index = bisect_right(positions, at)
                        end = positions[index] if index < len(positions) else float("inf")
                        owned = any(owner_id == id(message) for *_, owner_id in waiting.get(call_id, ()))
                        if not owned and has_answer(skipped_answers.get(call_id, ()), at, end):
                            continue
                        only_caller = len(positions) <= 1 and index == len(positions)
                        count += has_answer(stored_answers.get(call_id, ()), at, end) or any(
                            only_caller or owner_id == id(message)
                            or (at < sid < end if sid else owner in (None, at))
                            for sid, owner, owner_id in waiting.get(call_id, ()))
                    if count:
                        pending = i, at, count
                    answered.difference_update(opens)
            return pending

        def sourced(leaf) -> bool:
            return any(ids_of(m, ids) for m, ids in leaf)

        if self._store_complete_blocked and not sourced(out):
            out = []  # rows without a stored source cover nothing: the ways out below are for this leaf too
        hole_stop = None  # #1998: (hole, taken rows not emitted) of the cut that empties the leaf
        before_pending = None
        while out:
            accounted = {s for m, ids in out for s in ids_of(m, ids)} | set(excluded) | ignored | passive
            last = max((s for m, ids in out for s in ids_of(m, ids)), default=0)
            hole = next((int(row["store_id"]) for row in rows
                         if int(row["store_id"]) < last and int(row["store_id"]) not in accounted), None)
            cut = (next(i for i, (m, ids) in enumerate(out) if any(s > hole for s in ids_of(m, ids)))
                   if hole is not None else None)
            # The escape and lift can run only if the cut empties the leaf.
            restore = hole is not None and before_pending is not None and not (
                cut == 0 and allow_retained_escape and self._retained_escape_enabled and (
                    (self._store_complete_blocked and not escape_retained)
                    or (lift_allowed and lifted_budget() > budget)))
            if hole is None or restore:
                if restore:
                    # The walk prefix lost a lower store ID carried by a later walk row.
                    out, pending = before_pending
                    complete = False
                else:
                    pending = pending_caller() if recognize else None
                if pending is not None:
                    i, caller_id, count = pending
                    if restore:
                        key = self._hold_conversation_key()
                        logged = self.__dict__.setdefault("_open_tool_group_cut_logged", set())
                        if key in logged:
                            break
                        logged.add(key)
                    elif any(ids_of(m, ids) for m, ids in out[:i]):
                        if before_pending is None:
                            before_pending = out[:], pending
                        del out[i:]
                        complete = False
                        continue
                    scope = _UID_DROP_INPUT.get()
                    if restore or scope is None or not scope.open_tool_group_logged:
                        logger.info("LCM store-complete leaf: first tool group remains open caller_store_id=%d pending=%d%s",
                                    caller_id, count, " reason=contiguity" if restore else "")
                        if scope is not None and scope.owner is self:
                            scope.open_tool_group_logged = True
                break
            out = out[:cut]
            complete = False
            if not sourced(out):
                out = []
                self._store_complete_empty_reason = "leaf input cannot form a contiguous stored prefix"
                hole_stop = (hole, len(taken - accounted))
        if copy_proofs and not any(ids_of(m, ids) for m, ids in out):
            return self._store_complete_input(chunk, given_claims, full_map, view, raw_chunk, frontier, carry,
                                              budget, accounted_ids, scale=scale, scanned=(rows, truncated), copy_lookup=({}, set()),
                                              escape_retained=escape_retained, allow_retained_escape=allow_retained_escape,
                                              lift_allowed=lift_allowed, prefix_retry=prefix_retry,
                                              retry_allowed=retry_allowed, retry_budget=retry_budget,
                                              prepared_end=prepared_end, fresh_tail_start=fresh_tail_start,
                                              hidden_budget=hidden_budget)
        if not out and allow_retained_escape and self._retained_escape_enabled:
            blocked_row = self._store_complete_blocked
            lifted = lifted_budget()
            if (blocked_row and not escape_retained) or (not blocked_row and lift_allowed and
                    self._store_complete_empty_reason == "leaf input cannot form a contiguous stored prefix"
                    and lifted > budget):
                result = self._store_complete_input(
                    chunk, given_claims, full_map, view, raw_chunk, frontier, carry,
                    budget if blocked_row else lifted, accounted_ids, scale=scale, scanned=(rows, truncated),
                    copy_lookup=copy_lookup, escape_retained=bool(blocked_row) or escape_retained,
                    allow_retained_escape=not escape_retained, lift_allowed=lift_allowed and bool(blocked_row),
                    prefix_retry=prefix_retry, retry_allowed=retry_allowed, retry_budget=retry_budget,
                    prepared_end=prepared_end, fresh_tail_start=fresh_tail_start, hidden_budget=hidden_budget)
                if blocked_row is not None:
                    self._store_complete_blocked = blocked_row
                return result
        if hole_stop is not None and not out:
            # #1998: a chunk row stored above a later chunk row (a claim on an unmapped row) holds back
            # every row behind it; when the walk stops first (the budget, a truncated scan), their claims
            # become a hole. Once, retry on the tool-group-safe chunk prefix before the blocking row: the
            # rows cut off stay retained host rows, which the #1162 escape summarises from the store.
            hole, pending = hole_stop
            self._store_complete_hole = hole  # Refs #2815: retain the id even when the outer stop is retained.
            holder = next((k for k in range(index, len(chunk)) if hole in claims.get(id(chunk[k]), ())), None)
            end = tool_group_safe_end(chunk, index) if holder is not None else 0
            retry = (prefix_retry and holder is not None and retry_allowed
                     and self._retained_escape_enabled)  # Refs #2815: escape frames too, top caller permitting
            logged = self.__dict__.setdefault("_contiguity_hole_logged", set())
            if str(self._conversation_id or "") not in logged:
                logged.add(str(self._conversation_id or ""))
                logger.info(
                    "LCM contiguity hole: conversation=%s hole_store_id=%d role=%s taken_not_emitted=%d "
                    "blocking_chunk_index=%d/%d blocking_position=%d truncated=%s budget=%d used=%d prefix_retry=%s retry_budget=%d",
                    self._conversation_id, hole, next((row.get("role") for row in rows if int(row["store_id"]) == hole), None),
                    pending, index, len(chunk), position(chunk[index]) if index < len(chunk) else 0, truncated,
                    budget, used, retry, retry_budget)
            if retry:
                prefix = chunk[:end if end <= index else 0]  # never extended through the blocking row
                cut = {id(message) for message in chunk[len(prefix):]}
                raw_end = next((i for i, message in enumerate(raw_chunk) if id(message) in cut), len(raw_chunk))
                result = self._store_complete_input(
                    prefix, {id(m): given_claims[id(m)] for m in prefix if id(m) in given_claims}, full_map, view,
                    raw_chunk[:raw_end] if prefix else [], frontier, carry, min(budget, retry_budget),
                    accounted_ids, allow_retained_escape=True, lift_allowed=False, prefix_retry=False,
                    retry_allowed=False, prepared_end=prepared_end, fresh_tail_start=fresh_tail_start,
                    hidden_budget=hidden_budget)
                if result is None:  # the prefix is today's input; the caller would read None as the whole chunk
                    result = [(message, []) for message in prefix]
                # A claim of a cut row (a composite or carrier the retry cannot re-identify) may reach this leaf
                # only through the #1162 escape. Read as hidden input it would be summarised while its holder
                # stays in view with no pending escape, and a later leaf would summarise that text again.
                # A cut claim recorded as a copy exclusion would likewise lose its lineage to the holder.
                cut_claims = {sid for message in chunk[len(prefix):] for sid in given_claims.get(id(message), ())}
                escaped_ids = {sid for sid, *_ in self._store_complete_escaped}
                excluded_ids = set(self._store_complete_excluded) | set(self._store_complete_copy_exclusion_proofs)
                if cut_claims & ({sid for _message, ids in result for sid in ids} - escaped_ids | excluded_ids):
                    result = []
                if result:
                    self._store_complete_cut = True
                    return result
                self._store_complete_empty_reason, self._store_complete_blocked = _CONTIGUITY, None
                self._store_complete_escaped, self._store_complete_order = [], {}
                self._store_complete_excluded, self._store_complete_cut = [], False
                self._store_complete_copy_exclusion_proofs = {}
        if not out or (not any(ids_of(m, ids) for m, ids in out)
                       and all(self._is_context_summary_content(m.get("content")) for m in chunk)):
            if not self._store_complete_blocked and not self._store_complete_empty_reason:
                # This branch already established that no output row carries a source.
                self._store_complete_empty_reason = (
                    f"leaf input has no stored source rows (input_rows_without_source={len(out)})")
            return []  # nothing to cover: at most a host summary of rows already at or below the frontier
        self._store_complete_larger = larger_from is not None and larger_from < len(out)
        if self._store_complete_larger and stamp_charges is not None:
            # A late contiguity or tool-group cut may have removed charges.
            self._store_complete_larger_stamp_charge = sum(stamp_charges[:len(out)])
        emitted = sum(1 for message, _ids in out if id(message) in in_chunk)
        self._store_complete_escaped = [(sid, m.get("role"), escaped[sid])
                                        for m, ids in out for sid in ids if sid in escaped]
        # #2007: the walk above decides WHICH rows the leaf takes and their order (a host prefix of the chunk,
        # which _leaf_consumption and a rescue prefix rely on); the summarizer reads them in store order, each
        # tool group whole, through the rank published in _store_complete_order.
        # A call group is an assistant row with tool calls plus every tool row that answers it: the call with
        # that id stored nearest before the result, else the nearest preceding one in the walk (a repeated id
        # follows the store, #2011). Every other row with a store id is its own unit; a row
        # without one (position 0) stays behind the row before it, a leading one first. A group sorts at
        # its call's store position or, when the call has none, at its earliest stored result; inside it
        # the call stays first and its results follow in store order. A leaf whose stored rows are already
        # in store order gets no rank, even when the store holds a row inside a group; in a regrouped
        # leaf such a row follows the group. The sorts are stable.
        answered = {call_id for message, _ids in out for call_id in caller_ids(message)}
        parts, part = [], None  # part = [row, *id-less rows behind it], in walk order
        for message, ids in out:
            if tool_id(message) in answered or caller_ids(message) or position(message, ids) or part is None:
                part = [(message, ids)]
                parts.append(part)
            else:
                part.append((message, ids))
        heads, owners = {}, {}  # walk index of a unit's head -> unit; call id -> [(store position, walk index)]
        for index, part in enumerate(parts):
            if caller_ids(part[0][0]):
                heads[index] = [part]  # unit = [[head, *id-less], [result, *id-less], ...]
                for call_id in caller_ids(part[0][0]):
                    owners.setdefault(call_id, []).append((position(*part[0]), index))
        for index, part in enumerate(parts):
            if index in heads:
                continue
            at, mine = position(*part[0]), owners.get(tool_id(part[0][0]), [])
            owner = max([o for o in mine if at and 0 < o[0] < at], default=None) or max(
                [o for o in mine if o[1] < index], key=lambda o: o[1], default=None)
            if owner is None:
                heads[index] = [part]
            else:
                heads[owner[1]].append(part)
        units = [heads[index] for index in sorted(heads)]

        def by_position(parts) -> list:  # stable; a part without a store id keeps its predecessor's key
            keys, key = [], 0
            for unit_parts in parts:
                key = position(*unit_parts[0][0]) or min((p for p in (position(*r[0]) for r in unit_parts[1:]) if p),
                                                        default=0) or key
                keys.append(key)
            return [item for _key, item in sorted(zip(keys, parts), key=lambda pair: pair[0])]
        stored = [p for p in (position(m, ids) for m, ids in out) if p]
        if any(a > b for a, b in zip(stored, stored[1:])):
            ordered = [pair for unit in by_position(units)
                       for part in [unit[0], *(p[0] for p in by_position([[r] for r in unit[1:]]))] for pair in part]
            self._store_complete_order = {id(m): i for i, (m, _ids) in enumerate(ordered)}
        if recognize:
            self._store_complete_substitutes = {id(m): substitutes[id(m)] for m, _ids in out if id(m) in substitutes}
        if emitted == len(out) == len(chunk) and not excluded and not any(ids for _m, ids in out):
            return None  # nothing hidden, claimed or excluded: today's input and mapping
        last = max(s for m, ids in out for s in ids_of(m, ids)) if any(ids_of(m, ids) for m, ids in out) else frontier
        self._store_complete_excluded = [store_id for store_id in excluded if store_id < last]
        self._store_complete_copy_exclusion_proofs = {c: t for c, t in copy_proofs.items() if c < last}
        self._store_complete_cut = emitted < len(chunk) or not complete
        logger.info(
            "LCM store-complete leaf: frontier=%d last=%d rows=%d host_rows=%d/%d hidden=%d excluded=%d copies=%d cut=%s",
            frontier, last, len(out), emitted, len(chunk), len(out) - emitted,
            len(self._store_complete_excluded), len(self._store_complete_copy_exclusion_proofs), self._store_complete_cut,
        )
        return out
