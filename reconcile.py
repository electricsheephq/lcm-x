"""Ingest-cursor reconciliation and replay-identity for the LCM engine (WS5 Seam 4).

The ``ReconcileMixin`` holds the machinery that reconciles the persisted store
tail against the active message list after a process restart, plus the stable
replay-identity primitives it relies on. These methods were lifted verbatim out
of ``LCMEngine`` and continue to run bound to the engine instance (``self`` is
the ``LCMEngine``), so they read the engine's runtime state (``_store``,
``_session_id``, ``_config``, ``_ingest_cursor`` is written by the engine from
the value these return) and call back into engine helpers through normal
attribute lookup. ``LCMEngine`` mixes this in, so no call site and no test
changes.

``_PRESERVED_OBJECTIVE_CONTEXT_PREFIX`` lives here (used by the reconciliation
scan) and is re-exported to ``engine.py``; the two tool-call-identity
staticmethods reference the mixin class directly rather than ``LCMEngine`` to
avoid an import cycle (staticmethod resolution is identical).
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import re
import sqlite3
import sys
import threading
import time
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from .aux_session import _DELEGATE_SOURCE
from .compress_run import client_spans
from .config import host_message_uid_mode, identity_anchor_enabled, uid_recognition_enabled
# Keep this facade: runtime callers and patch seams resolve projection here.
from .emission_projection import (
    EmissionProjectionEntry as EmissionProjectionEntry,
    EmissionProjection as EmissionProjection,
    _emission_identity as _emission_identity,
    _emission_candidate_rows as _emission_candidate_rows,
    _finalize_emission_descriptors as _finalize_emission_descriptors,
    _carrier_emission_key as _carrier_emission_key,
    _descriptor_shape_is_well_formed as _descriptor_shape_is_well_formed,
    _project_emitted_occurrences as _project_emitted_occurrences,
)
from .externalize import (
    _mark_stands_alone,
    extract_externalized_ref,
    externalized_tool_result_has_persisted_output_marker,
    find_externalized_tool_result_content_for_call,
    has_embedded_externalized_placeholder,
    is_externalized_placeholder,
    load_externalized_payload,
)
from .ingest_content import _EXTERNALIZED_PLACEHOLDER_PREFIX
from .ingest_persisted import _PERSISTED_OUTPUT_TAG, _safe_hermes_spillover_file, _safe_temp_hermes_results_file
from .ingest_protection import (
    _add_inline_persisted_output_generation_metadata,
    _add_inline_persisted_output_identity_metadata,
    _expected_persisted_output_chars,
    _has_inline_persisted_output_generation_metadata,
    _has_lossy_sensitive_redaction,
    _is_hermes_persisted_output_marker,
    _json_has_duplicate_object_keys,
    _persisted_output_marker_identity_digest,
    _persisted_output_saved_path,
    protect_messages_for_ingest,
    recover_hermes_persisted_output_with_file_stat,
    redact_sensitive_value,
)
from .db_bootstrap import session_route_names
from .lifecycle_state import (
    COMPACTION_COMMIT_PROOF_METADATA_PREFIX as _COMPACTION_COMMIT_PROOF_METADATA_PREFIX,
)
from .lifecycle_state import reowned_emission_prefix, reowned_session_rows_key
from .message_content import (
    canonical_value,
    host_send_time,
    normalize_content_value,
    shows_send_times,
    text_content_for_pattern_matching,
)
from .sanitize import _clean_active_assistant_message
from .store import _normalize_observed_at
from .survival_codec import _PROJECTED_PREFIX

import logging

logger = logging.getLogger(__name__)

_PRESERVED_OBJECTIVE_CONTEXT_PREFIX = "[Current user objective preserved from compacted history]"
_UID_ON_CURSOR_CUT_BUDGET = 64
_PRESERVED_TODO_CONTEXT_PREFIX = "[Your active task list was preserved across context compression]"
# The host's todo snapshot (hermes-agent tools/todo_tool.py TodoStore.format_for_injection) is the
# header, one line per kept item ("- [>] 1. text (in_progress)", subtasks indented two spaces), and
# optionally "\n\n" + the pruned-skill reload notice (agent/conversation_compression.py
# _pruned_skill_reload_notice). The host's consecutive-user merge (agent/agent_runtime_helpers.py
# _merge_consecutive_users) can glue the NEXT user row behind it after "\n\n": content (#516).
_TODO_ITEM_LINE_RE = re.compile(r"(?:  )*- \[[ x>~?]\] ")
_TODO_ITEM_END_RE = re.compile(r" \((?:pending|in_progress|completed|cancelled)\)$")
_PRUNED_SKILL_RELOAD_NOTICE_HEADER = "[Skills pruned during compression — reload before acting on these tasks]"
_TODO_CLOSING_LINE = "[End of preserved task list]"  # Hermes v0.23.6 and newer
# #773: the host's anti-growth salvage (hermes-agent agent/context_compressor.py _PRUNED_TOOL_PLACEHOLDER,
# salvage_grown_transcript) rewrites an old tool output in its list to exactly this text and keeps the
# tool_call_id. The rewritten row is the stored occurrence, not a new one; the store keeps the full output.
_HERMES_PRUNED_TOOL_PLACEHOLDER = "[Old tool output cleared to save context space]"
# hermes-agent agent/context_compressor.py ``_SALVAGE_KEEP_RECENT_TOOLS``: the salvage never clears the newest two
# tool outputs of its list (the only writer of the placeholder), and the host only appends after it.
_HERMES_SALVAGE_KEEP_RECENT_TOOLS = 2
# The salvage clears only string outputs longer than this (context_compressor.py _PRUNE_MIN_CHARS), so a
# placeholder stands only for a stored row longer than this.
_HERMES_PRUNE_MIN_CHARS = 200


def _hermes_salvage_protected_positions(messages) -> set[int]:
    """Positions salvage cannot clear, always measured in the complete host list."""
    return set([i for i, message in enumerate(messages) if message.get("role") == "tool"]
               [-_HERMES_SALVAGE_KEEP_RECENT_TOOLS:])


def _is_stored_nonstring_content(text: str) -> bool:
    """#1385: canonical non-string storage cannot prove a salvage-clearable string.

    normalize_content_value loses the original kind. Any canonical JSON non-string
    (including untyped lists, plain dicts and scalars) may have been non-string content.
    A byte-identical string therefore fails closed too: duplicate rather than lose a row.
    """
    if not text:
        return False
    try:
        value = json.loads(text)
        return not isinstance(value, str) and json.dumps(value, ensure_ascii=False, sort_keys=True) == text
    except (TypeError, ValueError, RecursionError):
        return False


_MODEL_SWITCH_NOTIFICATION_PREFIX = "[Note: model was just switched from "
# When the user sends a message mid-turn (/steer), the host wraps it in this
# block (hermes-agent agent/prompt_builder.py format_steer_marker).  Hermes
# 0.21.1 and earlier appended the block in place to a tool result already
# sitting in the message list (agent/agent_runtime_helpers.py,
# agent/conversation_loop.py).  Hermes 0.21.2 and later -- the tested hosts --
# instead insert it as a standalone, unstamped user row right after the newest
# tool result (agent/turn_iteration_prep.py _inject_steer_after_newest_tool_result);
# at a turn's first iteration that row lands before the steady-state ingest
# cursor, where the #436 audit stores it (#633).  This block handling concerns
# the in-place shape: the stored row and the replayed row can differ by exactly
# this block, in EITHER direction, so the block is stripped from the replay
# identity to keep matching stable across the split.  A standalone steer row
# carries no ``tool_call_id`` and is never stripped (see below).
#
# The strip is only sound when the block's text is ALREADY durable.  The host
# never removes the marker once appended (no strip site exists in the host) and
# persists the mutated list verbatim (run_agent.py:_persist_session ->
# _flush_messages_to_session_db), so the in-place direction is "stored WITHOUT,
# replayed WITH": a steer appended to a tool row LCM had already ingested.
# (On the steady-state path that in-place shape is still not stored: #633.)
# Stripping that unconditionally lets reconciliation advance past the enriched
# row, and the user's out-of-band text — a genuine instruction, per the host's
# own STEER_CHANNEL_NOTE — never reaches the store.  So the incoming side is
# stripped only against proof that the block is already persisted; without that
# proof the row stays distinct and is re-ingested (duplicate-over-loss, which is
# this engine's standing direction on the reconcile path).
#
# That proof must be bound to the OCCURRENCE, not to the block text.  The marker
# header is a static constant (hermes-agent agent/prompt_builder.py:675
# STEER_MARKER_OPEN — no timestamp, no sequence, no id), so a user who repeats an
# instruction verbatim produces byte-identical blocks on different tool rows.
# Proving durability from the text alone lets the first occurrence vouch for the
# second, which collapses the second enriched row onto its stored pre-steer copy
# and drops the repeat — the same loss this gate exists to prevent, one row over.
# So the proof requires the store to hold THIS row already carrying the block,
# and it counts occurrences: the same steer repeated while ONE tool result is
# active appends two byte-identical blocks to that row, so a membership test
# would let the single stored copy vouch for both and lose the second.
_OOB_MESSAGE_BLOCK_RE = re.compile(
    r"\[OUT-OF-BAND USER MESSAGE[^\]]*\].*?\[/OUT-OF-BAND USER MESSAGE\]",
    re.DOTALL,
)
_OOB_MESSAGE_BLOCK_MARKER = "[OUT-OF-BAND USER MESSAGE"
# Bound on the durable tail scanned for out-of-band block proof.  A miss is the
# safe direction (no strip -> the row is re-ingested), so the bound only costs
# a duplicate on pathologically long sessions.
_OOB_DURABILITY_SCAN_LIMIT = 512

# Replay-proof metadata namespaces. All are session-scoped, versioned, bounded
# and best-effort. They are kept strictly separate so provenance controls
# consumption:
#   * ENGINE-assembled compacted snapshots (proven by this engine emitting them
#     as provider-visible context) are consumed by ordinary ingest/compress.
#   * SESSION-END full-history snapshots (proven only by a successful
#     current-session ``on_session_end`` persistence) are consumed ONLY by the
#     current-session full-history session-end ingest, never by ordinary ingest.
#   * NATIVE-RECOVERY snapshots are exact engine-emitted host handoffs. Ordinary
#     ingest consumes them, and a host-confirmed compression boundary may copy
#     them to the new session segment.
# Host-supplied session-end history must never leak proof into normal ingest.
_COMPACTED_ACTIVE_REPLAY_METADATA_PREFIX = "compacted_active_replay_snapshot_digests"
_SESSION_END_REPLAY_METADATA_PREFIX = "session_end_replay_snapshot_digests"
_NATIVE_RECOVERY_REPLAY_METADATA_PREFIX = "native_recovery_replay_snapshot_digests"
# Version 3 hashes proof identities (_proof_user_identity). A version-2 (rc3)
# proof hashed exact identities and is still verified with them. Version 4 adds
# descriptors; legacy versions never authorize generated-span removal.
_COMPACTION_COMMIT_PROOF_VERSION = 4
# The durable record keeps the version-3 label v0.24.0's reader accepts (it
# reads versions 2 and 3 only), so a rollback still compacts (#517); version-4
# descriptors ride along under "descriptor_version".
_COMPACTION_COMMIT_PROOF_WIRE_VERSION = 3


def _merged_composite(entry) -> bool:
    """Bytes past a proven occurrence's recorded suffix: a row the host merged into it (#499).
    That is new content, stored whole; its remainder alone never proves replay (F2)."""
    return entry is not None and entry.kind != "recovery_base" and entry.generated_span is not None and len(
        entry.effective_identity[1].strip().encode("utf-8")
    ) > (entry.suffix_length or 0)


def _host_row_key(message) -> Optional[list]:
    """#1013: a row's strongest host identity: its platform message id (``message_id`` once the
    host restores it), else its host timestamp, else None (same text alone is never identity)."""
    host_id = message.get("platform_message_id") or message.get("message_id")
    if host_id is not None and str(host_id).strip():
        return ["id", str(host_id)]
    observed_at = _normalize_observed_at(message.get("timestamp"))
    return None if observed_at is None else ["ts", observed_at]


def _proof_user_identity(identity):
    """Identity compared against a commit proof: user content without edge whitespace
    (Hermes ACP persists ``prompt.strip()``). Proof-bound positions only (#498)."""
    if identity[0] != "user":
        return tuple(identity)
    return (identity[0], identity[1].strip(), *identity[2:])


def _merge_append_cut(identity, is_base, start: int = 0) -> bool:
    """#535: plain user ``identity`` is a row ``is_base`` accepts, the exact joiner of Hermes'
    consecutive-user merge (``prev + "\\n\\n" + next``), then a non-blank row. Bounded: the
    first 64 cuts at or after ``start``."""
    cut = start - 1 if identity[0] == "user" and tuple(identity[2:]) == ("", "", "") else None
    for _ in range(64 if cut is not None else 0):
        cut = identity[1].find("\n\n", cut + 1)
        if cut < 0:
            return False
        head = (identity[0], identity[1][:cut], *identity[2:])
        if head[1].strip() and identity[1][cut + 2:].strip() and is_base(head):
            return True
    return False


# Per stored user row, keyed by store_id (survives rotation and restart): the
# identity content of the form a host rewrote that row to in place (#498).
_HOST_REWRITE_IDENTITY_METADATA_PREFIX = "host_rewrite_identity"
# The in-process override cache is read-through (a miss reloads from metadata): FIFO-bounded.
_HOST_REWRITE_OVERRIDE_CACHE_CAP = 1024
# Set only while the digests of a commit proof are read that an older version wrote: they took a text that quotes a file mark
# for the file.
_QUOTED_MARKS_AS_FILES: contextvars.ContextVar[bool] = contextvars.ContextVar("lcm_quoted_marks_as_files", default=False)


def _commit_proof_identity_digest(identity) -> str:
    """Digest of one replay identity in the durable compaction-commit proof (#483)."""
    return hashlib.sha256(
        json.dumps(list(identity), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _emitted_user_replay_digest(message) -> str:
    """Literal user emission identity, including the carrier's host occurrence keys."""
    return _commit_proof_identity_digest((
        *_emission_identity(message), message.get("message_uid"), message.get("_absorbed_message_uids"),
    ))


def _contains_identity_window(
    haystack: list[tuple[str, str, str, str, str]],
    needle: list[tuple[str, str, str, str, str]],
    literal_prefix: list[tuple[str, str, str, str, str]] | None = None,
) -> bool:
    """True when the candidate's admissible forms match a contiguous window.

    Suffix matching (``_matches_store_tail_suffix``) only proves replay of the
    END of the durable tail. A restarted host can replay a window from the
    middle of the session, so callers that carry their own anchor -- a durable
    ``tool_call_id`` -- use this instead. Callers MUST supply that anchor:
    a bare window match is a content coincidence, not replay evidence.
    """
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    starts = range(len(haystack) - width + 1)
    if not literal_prefix or literal_prefix == needle:
        # No literal form differs, so the shared rule is exact equality:
        # keep the C-level slice comparison on this restart-time scan.
        return any(haystack[start : start + width] == needle for start in starts)
    return any(
        ReconcileMixin._matches_store_tail_suffix(
            haystack[start : start + width], needle, literal_prefix,
        )
        for start in starts
    )


def _identity_window_positions(
    haystack: list[tuple[str, str, str, str, str]],
) -> dict[str, list[int]]:
    """Positions of each ``tool_call_id`` (identity field 2) in ``haystack``, ascending."""
    positions: dict[str, list[int]] = {}
    for index, identity in enumerate(haystack):
        positions.setdefault(identity[2], []).append(index)
    return positions


def _contains_anchored_identity_window(
    haystack: list[tuple[str, str, str, str, str]],
    needle: list[tuple[str, str, str, str, str]],
    literal_prefix: list[tuple[str, str, str, str, str]] | None,
    anchor: int,
    positions: dict[str, list[int]],
) -> bool:
    """``_contains_identity_window`` restricted to the starts aligned on ``needle[anchor]`` (#2924).

    Any matching window has, at ``anchor``, a row equal to the anchor's literal or admissible form,
    so its ``tool_call_id`` is one of those two forms' ids. ``positions`` (from
    ``_identity_window_positions(haystack)``) yields exactly those starts, and each one runs the
    same comparison as the full scan, so the answer is the full scan's.
    """
    if not needle or len(needle) > len(haystack):
        return False
    width = len(needle)
    if not 0 <= anchor < width or (literal_prefix and len(literal_prefix) != width):
        return _contains_identity_window(haystack, needle, literal_prefix)
    last_start = len(haystack) - width
    keys = {needle[anchor][2]}
    if literal_prefix:
        keys.add(literal_prefix[anchor][2])
    starts = sorted({
        position - anchor
        for key in keys
        for position in positions.get(key, ())
        if 0 <= position - anchor <= last_start
    })
    if not literal_prefix or literal_prefix == needle:
        return any(haystack[start : start + width] == needle for start in starts)
    return any(
        ReconcileMixin._matches_store_tail_suffix(
            haystack[start : start + width], needle, literal_prefix,
        )
        for start in starts
    )


def _has_lossy_redacted_identity(identity: tuple[str, str, str, str, str]) -> bool:
    """True when redaction collapsed any matched half of a replay identity.

    A replay identity is ``(role, content, tool_call_id, tool_calls,
    tool_name)``. Two of those five are model-authored payloads that
    ``_redact_active_replay_messages`` rewrites -- it redacts ``tool_calls``
    exactly as it redacts ``content`` -- and a ``password_assignment``
    placeholder deliberately omits the sha256 digest, so distinct same-length
    secrets normalize onto ONE value. Equality of a collapsed component is
    therefore not identity, whichever component was collapsed: the secret can
    sit in the call ARGUMENTS just as easily as in the tool result, and a
    fence that inspects only the result half proves replay of a call that was
    never made.
    """
    return _has_lossy_sensitive_redaction(identity[1]) or _has_lossy_sensitive_redaction(identity[3])


def _todo_closing_status_ahead(lines: list[str], start_index: int) -> list[bool]:
    """Precompute whether a later line before the next todo item carries a closing status suffix."""
    ahead = [False] * (len(lines) - start_index + 1)
    has_closing = False
    for index in range(len(lines) - 1, start_index - 1, -1):
        follow = lines[index]
        if _TODO_ITEM_LINE_RE.match(follow):
            has_closing = False
        elif _TODO_ITEM_END_RE.search(follow):
            has_closing = True
        ahead[index - start_index] = has_closing
    return ahead


def _todo_annotation_span(content: str, start: int) -> int:
    """#516: the end of the todo annotation whose header starts at ``start``: the header line, its
    item block (an item whose text holds a blank line runs on to its status), then a reload notice
    block; the host's closing line, where it writes one, ends all of it. Past that, after a blank
    line, is a row the host merged in: kept, never cut."""
    lines = content[start:].split("\n")
    end = start + len(lines[0])
    if len(lines) < 2 or not _TODO_ITEM_LINE_RE.match(lines[1]):
        return end  # no item line: not a rendered snapshot (the host renders none), the header alone
    notice = open_item = False
    closing_ahead: list[bool] | None = None
    closing_base = 0
    for index, line in enumerate(lines[1:], 2):
        if line == _TODO_CLOSING_LINE and not open_item:
            return end + 1 + len(line)
        if not line.strip() and not open_item:
            if notice or index >= len(lines) or not lines[index].startswith(_PRUNED_SKILL_RELOAD_NOTICE_HEADER):
                break
            notice = True
        elif line.strip() and not notice:
            if _TODO_ITEM_END_RE.search(line):
                open_item = False
            else:
                if closing_ahead is None:
                    closing_base = index
                    closing_ahead = _todo_closing_status_ahead(lines, closing_base)
                open_item = closing_ahead[index - closing_base]
        end += 1 + len(line)
    return end


def _is_whole_preserved_todo_text(text: str) -> bool:
    """Return true only when ``text`` is a standalone preserved task list with no trailing user body."""
    stripped = text.lstrip()
    if not stripped.startswith(_PRESERVED_TODO_CONTEXT_PREFIX):
        return False
    end = _todo_annotation_span(stripped, 0)
    if not stripped[end:].strip():
        return True
    if "\n\n" in stripped or "\n" not in stripped:
        return False
    return not _TODO_ITEM_LINE_RE.match(stripped.split("\n", 2)[1])


class _UidStoreMap(dict):
    def __init__(self, ids, legacy, held=None):
        super().__init__(ids)
        self._legacy = lru_cache(maxsize=1)(legacy)
        self.held = {} if held is None else held

    def legacy_id(self, message_id):
        return self._legacy().get(message_id)


# Keep the syntax in sync with PlaceholderLedgerMixin._is_ignored_active_replay_placeholder.
# A match still needs the live ledger check.
_IGNORED_REPLAY_PLACEHOLDER_RE = re.compile(
    r"\[LCM active replay placeholder: message ignored; "
    r"kind=ignored_message; "
    r"scope=ignored_message_pattern; field=content; "
    r"chars=\d+; bytes=\d+; sha256=[0-9a-f]{16}\]"
)


@dataclass(frozen=True, slots=True)
class _ReplayProjectionRow:
    role: Any
    content: Any
    digit_limit: int
    text: str
    volatile_placeholder: bool
    possible_ignored_placeholder: bool
    identity: tuple[str, str, str, str, str]
    quarantined_identity: bool


def _walk_snapshot_fields(msg: Dict[str, Any]) -> tuple:
    """A row's replay-identity fields for the walk facts' re-read (#2924 T1-657). A list (structured parts,
    tool calls) is kept as canonical JSON, so an in-place change, including a type change such as 1 to true,
    is seen; a scalar is kept with its type. Raises when a list cannot be encoded."""
    return tuple(
        ("json", json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
        if type(value) is list else (type(value), value)
        for value in map(msg.get, _REPLAY_IDENTITY_FIELDS)
    )


@dataclass(eq=False, repr=False)
class _WalkProjection:
    """Whole-list projection facts for one restart walk (#2924 part 2b).

    Built once when no ignore pattern is configured and no row can be a ledger-checked ignored
    placeholder, so each row's projection depends on the row alone. Candidate ``k`` is the prefix
    ``messages[:k]``; its lists are the leading entries below ``k`` (positions ascending), handed out
    as buffers truncated in place because the walk's cursor only descends.
    """

    digit_limit: int
    vis_pos: list[int]
    vis_msgs: list[Dict[str, Any]]
    vis_ids: list[tuple[str, str, str, str, str]]
    lit_vis: list[tuple[str, str, str, str, str]]
    np_pos: list[int]
    np_msgs: list[Dict[str, Any]]
    np_ids: list[tuple[str, str, str, str, str]]
    lit_np: list[tuple[str, str, str, str, str]]
    first_quarantined: int
    np_marker_idx: list[int]
    np_marker_text: list[str]
    np_first_lossy: int
    np_anchor_idx: list[int]
    np_user_idx: list[int]
    buffers: list[list] = field(default_factory=list)
    buffer_counts: tuple[int, int] = (-1, -1)
    # T1-657: each row's replay-identity fields as the facts read them (identity first, then equality).
    snapshot: list[tuple[Dict[str, Any], tuple]] = field(default_factory=list)

    def rows_same(self) -> bool:
        """True when every row the facts read still has the fields they read (one O(n) pass)."""
        try:
            return all(_walk_snapshot_fields(msg) == fields for msg, fields in self.snapshot)
        except Exception:  # a field that cannot be encoded now (or changed while read): treat it as changed
            return False

    def rows_unchanged(self) -> bool:
        """``rows_same`` under the digit limit the facts were built with (the check after a walk)."""
        return sys.get_int_max_str_digits() == self.digit_limit and self.rows_same()

    def counts(self, cursor: int) -> tuple[int, int]:
        return bisect_left(self.vis_pos, cursor), bisect_left(self.np_pos, cursor)

    def lists(self, vc: int, nc: int) -> list[list]:
        """[visible, visible ids, literal visible, identity msgs, identity ids, literal identity]."""
        if not self.buffers or vc > self.buffer_counts[0] or nc > self.buffer_counts[1]:
            self.buffers = [list(self.vis_msgs), list(self.vis_ids), list(self.lit_vis),
                            list(self.np_msgs), list(self.np_ids), list(self.lit_np)]
        for index, buffer in enumerate(self.buffers):
            del buffer[(vc if index < 3 else nc):]
        self.buffer_counts = (vc, nc)
        return self.buffers

    def anchor_indexes(self, nc: int) -> list[int]:
        return self.np_anchor_idx[: bisect_left(self.np_anchor_idx, nc)]

    def has_user_between(self, after: int, nc: int) -> bool:
        index = bisect_left(self.np_user_idx, after + 1)
        return index < len(self.np_user_idx) and self.np_user_idx[index] < nc

    def has_marker(self, nc: int) -> bool:
        return bool(self.np_marker_idx) and self.np_marker_idx[0] < nc

    def marker_texts(self, nc: int):
        for index, text in zip(self.np_marker_idx, self.np_marker_text):
            if index >= nc:
                return
            yield text


@dataclass(eq=False, repr=False)
class _TailReplayRun:
    """Stack-local inputs and prepared identities for one tail replay scan."""

    messages: List[Dict[str, Any]]
    stored_tail: list[tuple[str, str, str, str, str]]
    stored_tail_rows: list[Dict[str, Any]] | None
    allow_session_end_replay_proof: bool
    raw_session_count: int
    active_lineage_identities: dict[int, tuple[str, str, str, str, str]] = field(init=False)
    occurrence_by_id: dict[int, tuple[EmissionProjectionEntry, tuple[str, str, str, str, str] | None]] = field(init=False)
    v4: bool = field(init=False)
    scaffold_ids: set[int] = field(init=False)
    objective_ids: set[int] = field(init=False)
    active_identity: Callable[[Dict[str, Any]], tuple[str, str, str, str, str]] = field(init=False)
    pruned_source_ids: set[int] = field(init=False)
    sanitized_replay_tail: list[tuple[str, str, str, str, str]] = field(init=False)
    effective_session_count: int = field(init=False)
    sanitized_tail_collapsed: bool = field(init=False)
    effective_fresh_tail_count: int = field(init=False)
    engine_snapshot_digests: set[str] = field(init=False)
    native_recovery_snapshot_digests: set[str] = field(init=False)
    session_end_snapshot_digests: set[str] = field(init=False)
    stored_tool_identities: set[tuple[str, str, str, str, str]] = field(init=False)
    durable_replay_identities: set[tuple[str, str, str, str, str]] = field(init=False)
    native_prefix_digests: dict[int, str] = field(init=False)
    engine_prefix_digests: dict[int, str] = field(init=False)
    session_end_prefix_digests: dict[int, str] = field(init=False)
    # Pure identity transforms, scoped to this reconciliation invocation.
    # The prepared messages list retains every object used as an id key.
    literal_pruned_identities: dict[int, tuple[tuple, tuple[str, str, str, str, str]]] = field(
        default_factory=dict, init=False
    )
    persisted_marker_texts: dict[int, tuple[tuple[str, str, int], str]] = field(default_factory=dict, init=False)
    cleanup_identities: dict[
        tuple[tuple[str, str, str, str, str], int], tuple[str, str, str, str, str] | None
    ] = field(default_factory=dict, init=False)
    generationless_identities: dict[
        tuple[str, str, str, str, str], tuple[str, str, str, str, str]
    ] = field(default_factory=dict, init=False)
    generationless_sanitized_tail: list[tuple[str, str, str, str, str]] | None = field(default=None, init=False)
    # #2924: tool_call_id -> positions, built once per walk for each tail the window search reads.
    window_positions: dict[int, tuple[list, int, dict[str, list[int]]]] = field(default_factory=dict, init=False)

    def tail_window_positions(self, haystack: list[tuple[str, str, str, str, str]]) -> dict[str, list[int]]:
        entry = self.window_positions.get(id(haystack))
        if entry is None or entry[0] is not haystack or entry[1] != len(haystack):
            entry = (haystack, len(haystack), _identity_window_positions(haystack))
            self.window_positions[id(haystack)] = entry
        return entry[2]

    scaffold_positions: list[int] = field(init=False)
    projection_rows: dict[int, _ReplayProjectionRow] = field(default_factory=dict, init=False)
    # #2924 2b: None until built; False when a row's projection may read live state (2959's loop runs).
    walk_projection: Any = field(default=None, init=False)
    walk_facts: Any = field(default=None, init=False)  # the facts once built, kept if the walk switches to the loop
    walk_facts_stale: bool = field(default=False, init=False)  # a row the facts read had changed by that switch
    projection_visible: list[Dict[str, Any]] = field(default_factory=list, init=False)
    projection_identity_messages: list[Dict[str, Any]] = field(default_factory=list, init=False)
    projection_visible_prefix: list[tuple[str, str, str, str, str]] = field(default_factory=list, init=False)
    projection_prefix: list[tuple[str, str, str, str, str]] = field(default_factory=list, init=False)

    def persisted_marker_text(self, msg: Dict[str, Any]) -> str:
        role = msg.get("role")
        if str(role or "") != "tool":
            return ""
        content = msg.get("content")
        limit = sys.get_int_max_str_digits()
        inputs = (role, content, limit)
        cacheable = type(role) is str and type(content) is str
        entry = self.persisted_marker_texts.get(id(msg)) if cacheable else None
        # Tuple equality checks each field by identity before comparing its value.
        if entry is not None and entry[0] == inputs:
            return entry[1]
        content = normalize_content_value(content) or ""
        text = content if _is_hermes_persisted_output_marker(content) else ""
        if cacheable and sys.get_int_max_str_digits() == limit:
            self.persisted_marker_texts[id(msg)] = (inputs, text)
        return text


@dataclass(eq=False, repr=False)
class _TailReplayCandidate:
    """One cursor projection; computed fields stay unset until projection."""

    cursor: int
    candidate_messages: List[Dict[str, Any]]
    candidate_visible_messages: List[Dict[str, Any]] = field(init=False)
    filtered_candidate_placeholders: bool = field(init=False)
    candidate_has_scaffold_evidence: bool = field(init=False)
    candidate_has_quarantined_replay_evidence: bool = field(init=False)
    candidate_identity_messages: List[Dict[str, Any]] = field(init=False)
    candidate_visible_prefix: list[tuple[str, str, str, str, str]] = field(init=False)
    candidate_prefix: list[tuple[str, str, str, str, str]] = field(init=False)
    literal_prefix: list[tuple[str, str, str, str, str]] = field(init=False)
    walk_counts: tuple[int, int] | None = None  # #2924 2b: (visible, identity) counts on the walk projection
    matches_sanitized_tail: bool = field(init=False)
    matches_raw_tail: bool = field(init=False)
    has_durable_compacted_snapshot_replay: bool = field(init=False)
    candidate_has_tool_anchor: bool = field(init=False)
    candidate_has_lossy_redacted_replay_identity: bool = field(init=False)
    candidate_ends_with_replayed_tool_result: bool = field(init=False)
    matches_tool_anchored_stale_window: bool = field(init=False)
    candidate_has_persisted_marker: bool = field(init=False)
    matches_durable_persisted_output_full_replay: bool = field(init=False)
    candidate_has_unrecoverable_persisted_marker: bool = field(init=False)
    matches_inline_generation_cleanup_tail: bool = field(init=False)
    raw_suffix_needs_cleanup_equivalence: bool = field(init=False)
    candidate_has_system: bool = field(init=False)
    has_quarantined_singleton_replay: bool = field(init=False)
    has_externalized_singleton_replay: bool = field(init=False)
    has_persisted_marker_singleton_replay: bool = field(init=False)
    has_durable_persisted_marker_suffix_replay: bool = field(init=False)
    has_filtered_full_replay: bool = field(init=False)
    has_inline_generation_cleanup_replay: bool = field(init=False)
    has_inline_persisted_generation_suffix_replay: bool = field(init=False)
    has_tool_id_anchored_replay: bool = field(init=False)
    has_effective_full_replay: bool = field(init=False)
    has_raw_full_replay: bool = field(init=False)
    has_scaffold_suffix_replay: bool = field(init=False)
    has_raw_cleanup_replay: bool = field(init=False)


@dataclass(eq=False, repr=False)
class _StoreCursorRun:
    """Cross-phase locals for one restart reconciliation; never engine state."""

    messages: List[Dict[str, Any]]
    session_count: int
    allow_session_end_replay_proof: bool
    ingest_drop_decisions: Callable[[], list[bool]] | None = None
    original_messages: List[Dict[str, Any]] | None = None
    tail_limit: int = field(init=False)
    stored_tail: List[tuple[str, str, str, str, str]] = field(init=False)


def _strip_volatile_host_scaffolding(content: str) -> str:
    """Strip only the deterministic todo span (#516), then model-switch prefix."""
    _todo_idx = content.find(_PRESERVED_TODO_CONTEXT_PREFIX)
    if _todo_idx > 0 and content.startswith("[{") and "\n" not in content[:_todo_idx]:
        # Parts are one line. Hermes adds its list as a part of its own; a caption that quotes the heading cuts nothing off:
        # behind it stand the path and the picture.
        _todo_idx = content.rfind('}, {"text": "' + _PRESERVED_TODO_CONTEXT_PREFIX)
        if _todo_idx < 0:
            return content
        _todo_idx += len('}, {"text": "')
    if _todo_idx > 0:
        _tail = content[_todo_annotation_span(content, _todo_idx):]
        _rest = _tail[2:] if _tail.startswith("\n\n") else _tail  # one host delimiter, never user newlines
        if _rest.startswith(_MODEL_SWITCH_NOTIFICATION_PREFIX) and "]" in _rest:  # same rule as below
            _rest = _rest[_rest.find("]") + 1:].lstrip("\n")
        content = content[:_todo_idx].rstrip() + ("\n\n" + _rest if _rest.strip() else "")
    if content.startswith(_MODEL_SWITCH_NOTIFICATION_PREFIX):
        _bracket_end = content.find("]")
        if _bracket_end != -1:
            content = content[_bracket_end + 1:].lstrip("\n")
    return content


# Replay identities of rows that read no state are remembered, live and stored (#2856). The gate's kinds name
# every branch of the identity that reads the store, the DAG, disk, the config or engine state; a row carrying
# none of their markers (in its content or in any string of its tool calls) has an identity that is a function
# of its key alone. Markers with no importable constant are named once here: _EXTERNALIZED_REF_RE's two heads
# (externalize.py), survival_codec.bounded_call's argument key, and the line closing every rendered summary part
# (engine.py _verified_lcm_summary_prefix requires it before it reads the DAG).
_EXTERNALIZED_REF_HEADS = ("[Externalized ", "[GC'd externalized ")
_SURVIVAL_FIT_CALL_KEY = "lcm_survival_fit"
_SUMMARY_EXPAND_MARKER = "[Expand for details:"
_REPLAY_IDENTITY_MEMO_GATE = (
    ("projection", (_PROJECTED_PREFIX, _SURVIVAL_FIT_CALL_KEY)),
    ("pruned", (_HERMES_PRUNED_TOOL_PLACEHOLDER,)),
    ("oob", (_OOB_MESSAGE_BLOCK_MARKER,)),
    ("persisted", (_PERSISTED_OUTPUT_TAG,)),
    ("externalized", _EXTERNALIZED_REF_HEADS),
    ("ingest_placeholder", (_EXTERNALIZED_PLACEHOLDER_PREFIX,)),
    ("summary", (_SUMMARY_EXPAND_MARKER,)),
)
_REPLAY_IDENTITY_MEMO_MAX_ENTRIES = 65_536
_REPLAY_IDENTITY_MEMO_MAX_BYTES = 32 * 1024 * 1024  # R3: this memo's share of 64 MB with the token cache
_REPLAY_IDENTITY_MEMO_MAX_ROW_BYTES = 1024 * 1024


# JSON parsing gives up at a nesting depth that depends on the caller's stack depth, so a deeply nested string can
# parse at one call site and raise RecursionError at a deeper one. A remembered identity would hide that difference,
# so text whose brackets could nest anywhere near the limit is never remembered (its depth is at most this count).
_REPLAY_IDENTITY_MEMO_MAX_BRACKETS = 100


def _replay_identity_text_is_shallow(text: str) -> bool:
    # Canonicalisation decodes JSON strings found inside decoded JSON, and an escape can spell a bracket or another
    # backslash (\u005b, \u005c...). Every escape starts with one backslash and decodes to one character, so the
    # number of '[', '{' and '\\' characters never grows from one decode to the next: counting all three bounds the
    # nesting any decode depth can reach.
    return text.count("[") + text.count("{") + text.count("\\") <= _REPLAY_IDENTITY_MEMO_MAX_BRACKETS


def _shallow_replay_identity_text(text: str) -> str:
    if not _replay_identity_text_is_shallow(text):
        raise TypeError("not a replay identity memo input")
    return text


_REPLAY_IDENTITY_MEMO_MAX_DEPTH = 16  # containers nested deeper than this are never remembered (encoding depth)
# Any cache shortens the call path, so near the interpreter's recursion limit a fresh computation could raise where a
# hit would return. An admitted row nests at most MAX_BRACKETS + MAX_DEPTH + 1 = 117 levels, and canonicalisation uses
# at most about two Python frames per level plus the body's own frames (under 300 in all); a hit is served only with
# more headroom than that, so a fresh call there could not have raised either. With less, the row is computed fresh,
# exactly as before. Native (C) stack exhaustion from unusual host callback stacks is outside this bound.
_REPLAY_IDENTITY_MEMO_MIN_HEADROOM = 400


def _replay_identity_stack_headroom() -> int:
    frame, depth = sys._getframe(1), 0
    while frame is not None:
        depth, frame = depth + 1, frame.f_back
    return sys.getrecursionlimit() - depth


def _freeze_replay_identity_value(value: Any, depth: int = 0) -> tuple:
    """A hashable, type-tagged copy of a plain JSON value (exact str, int, float, bool, None, list, and dict with
    exact str keys, all the way down): True/1/1.0 never collide, dicts keep item order, floats compare by repr.
    Anything else raises TypeError (no memo): its identity may fall back to ``str(value)``."""
    kind = type(value)
    if depth > _REPLAY_IDENTITY_MEMO_MAX_DEPTH:
        raise TypeError("not a replay identity memo input")
    if kind is str:
        return ("s", _shallow_replay_identity_text(value))
    if kind is dict:
        if any(type(k) is not str or not _replay_identity_text_is_shallow(k) for k in value):
            raise TypeError("not a replay identity memo input")
        return ("d", tuple((("s", k), _freeze_replay_identity_value(v, depth + 1)) for k, v in value.items()))
    if kind is list:
        return ("l", tuple(_freeze_replay_identity_value(v, depth + 1) for v in value))
    if kind is bool:
        return ("b", value)
    if kind is int:
        return ("i", value)
    if kind is float:
        return ("f", repr(value))
    if value is None:
        return ("n",)
    raise TypeError("not a replay identity memo input")


def _frozen_replay_identity_walk(frozen: tuple) -> tuple[list, int]:
    """(every string of a frozen value, dict keys included, as survival_codec reads ``str(arguments)``;
    the summed ``sys.getsizeof`` of its tuples and leaves)."""
    strings, size, stack = [], 0, [frozen]
    while stack:
        node = stack.pop()
        tag, size = node[0], size + sys.getsizeof(node)
        if tag == "d":
            size += sys.getsizeof(node[1]) + sum(map(sys.getsizeof, node[1]))
            stack.extend(item for pair in node[1] for item in pair)
        elif tag == "l":
            size += sys.getsizeof(node[1])
            stack.extend(node[1])
        elif len(node) > 1:
            size += sys.getsizeof(node[1])
            if tag == "s":
                strings.append(node[1])
    return strings, size


def _replay_identity_memo_gate(role: str, content: str, frozen_calls: tuple) -> frozenset[str]:
    """The impure kinds a row carries; empty = its identity reads no state and may be remembered. Unconditional
    on ``role``, on ``stored_row`` and on the identity flags: over-approximation only costs a memo entry. Every
    string of the calls is scanned, dict keys included (a stored row's payload restore rewrites keys too)."""
    texts = [content, *_frozen_replay_identity_walk(frozen_calls)[0]]
    return frozenset(kind for kind, markers in _REPLAY_IDENTITY_MEMO_GATE
                     if any(marker in text for text in texts for marker in markers))


_REPLAY_IDENTITY_FIELDS = ("role", "content", "tool_calls", "tool_call_id", "tool_name", "name")
_REPLAY_IDENTITY_STORED_FIELDS = (*_REPLAY_IDENTITY_FIELDS, "session_id")  # read only by the payload restore


def _replay_identity_memo_key(fields: tuple, strip_carrier: bool, allow_pruned_tool_alias: bool,
                              stored_row: bool = False) -> tuple:
    """(key, frozen calls) from a row's _REPLAY_IDENTITY_FIELDS (_REPLAY_IDENTITY_STORED_FIELDS for a stored row),
    each read from the row once; TypeError when role, tool_call_id, tool_name, name or a stored row's session_id
    is not an exact str/None, or content and tool calls are not plain JSON all the way down (a subclass could
    compare equal to another value, an object falls back to its str())."""
    role, content, calls, call_id, tool_name, name, *session = fields
    if type(content) not in (str, list, dict, type(None)) or any(
            type(value) not in (str, type(None)) for value in (role, call_id, tool_name, name, *session)):
        raise TypeError("not a replay identity memo input")
    if type(content) is not str:
        _freeze_replay_identity_value(content)
    frozen_calls = _freeze_replay_identity_value(calls)
    role = role or "unknown"
    return (bool(stored_row), bool(strip_carrier), bool(allow_pruned_tool_alias), role,
            _shallow_replay_identity_text(normalize_content_value(content) or ""), call_id or "", frozen_calls,
            (tool_name or name or "") if role == "tool" else ""), frozen_calls


class _ReplayIdentityMemo:
    """One epoch's remembered identities; replaced whole on an epoch change or overflow."""
    __slots__ = ("epoch", "entries", "size", "lock")

    def __init__(self, epoch):
        self.epoch, self.entries, self.size, self.lock = epoch, {}, 0, threading.Lock()

    def __deepcopy__(self, memo):  # a copied engine starts with an empty memo and its own lock
        return _ReplayIdentityMemo(self.epoch)

    def remember(self, key: tuple, result: tuple, frozen_calls: tuple) -> None:
        # Accounted: every distinct string the key and the result hold, both tuples and every node of the
        # frozen calls. A race may count a row twice (an over-count) or compute it twice; a get never
        # returns another key's value, because an entry is only ever its own key's result.
        strings = {id(text): text for text in (*key[3:6], key[7], *result) if type(text) is str}
        size = (sum(map(sys.getsizeof, strings.values())) + sys.getsizeof(key) + sys.getsizeof(result)
                + _frozen_replay_identity_walk(frozen_calls)[1])
        if size > _REPLAY_IDENTITY_MEMO_MAX_ROW_BYTES:
            return
        with self.lock:  # the bound check and the insert are one step: concurrent inserts never pass the caps
            if (len(self.entries) >= _REPLAY_IDENTITY_MEMO_MAX_ENTRIES
                    or self.size + size > _REPLAY_IDENTITY_MEMO_MAX_BYTES):
                self.entries, self.size = {}, 0
            self.entries[key] = result
            self.size += size


# LCM's pointers to the file of a long user text, and to that of a long part of one. Both say how long it is.
_USER_TEXT_RE = re.compile(r"\[Externalized payload: kind=(?:raw|media)_payload; role=user; chars=(\d{1,12});")
_USER_TEXT_PART_RE = re.compile(
    r"\[Externalized LCM ingest payload: kind=ingest_payload; field=content; chars=([1-9]\d{0,11}); bytes=\d+; ref=([^;\]\s]+)\]")


class SessionRebound(RuntimeError):
    """The engine was bound to another chat while the list of this one was being read."""


def _can_be_parts(text) -> bool:
    """This stored text can be a message of parts, such as one with a picture: that is stored as JSON or as a pointer to its file."""
    try:
        return text.startswith(_EXTERNALIZED_REF_HEADS) or (text.startswith(("[", "{")) and json.loads(text) is not None)
    except (ValueError, RecursionError):
        return False


def _with_text(row, old, text) -> dict:
    """The user row with this text for its old one, also in ``api_content``: there the host puts context for the model behind
    the text, and sometimes a line in front. The place is the one that persist_sidecar_messages() finds the context by."""
    api = row.get("api_content")
    if type(api) is not str:
        return {**row, "content": text}
    at = 0 if api.startswith(old) else api.find(f"{old}\n\n")
    for block in _OOB_MESSAGE_BLOCK_RE.finditer(api) if at > 0 else ():
        if at < block.start():
            break
        if at < block.end():
            at = api.find(f"{old}\n\n", block.end())
    return {**row, "content": text, **({"api_content": api[:at] + text + api[at + len(old):]} if at >= 0 else {})}


def _clock(row) -> Optional[float]:
    """The row's own clock. None without one that can be read, whatever the host put there."""
    try:
        return _normalize_observed_at(row.get("timestamp"))
    except Exception:
        return None


def _sent_row(row) -> Optional[tuple[float, str]]:
    """(clock, text) of a user row. None for any other row, or without a clock."""
    text = row.get("content") if row.get("role") == "user" else None
    return (clock, text) if type(text) is str and (clock := _clock(row)) is not None else None


class ReconcileMixin:
    @staticmethod
    def _canonicalize_tool_call_identity_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: ReconcileMixin._canonicalize_tool_call_identity_value(val)
                for key, val in value.items()
            }
        if isinstance(value, list):
            return [ReconcileMixin._canonicalize_tool_call_identity_value(item) for item in value]
        if isinstance(value, str):
            stripped = value.strip()
            if stripped and stripped[0] in "[{":
                if _json_has_duplicate_object_keys(value):
                    return value
                try:
                    parsed = canonical_value(json.loads(value))
                except (TypeError, ValueError, json.JSONDecodeError):
                    return value
                if isinstance(parsed, (dict, list)):
                    canonical = ReconcileMixin._canonicalize_tool_call_identity_value(parsed)
                    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return value

    @staticmethod
    def _stable_tool_calls_identity(tool_calls: Any) -> str:
        if not tool_calls:
            return ""
        try:
            canonical = ReconcileMixin._canonicalize_tool_call_identity_value(tool_calls)
            return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError):
            return str(tool_calls)

    def _out_of_band_blocks_are_durable_for_row(
        self,
        *,
        tool_call_id: str,
        stripped: str,
        blocks: tuple[str, ...],
        store=None, session_id=None,
    ) -> bool:
        """True when this session's store already holds THIS row with these blocks.

        Proof that stripping is identity-transparent: the store's copy of this
        very row already carries the user's mid-turn text, so collapsing the
        incoming row onto it loses nothing.  The proof is bound to a UNIQUE ROW
        IDENTITY and occurrence-bound within it — a stored row qualifies only
        when it shares this row's ``tool_call_id``, carries at least as many
        copies of every block being stripped, and reduces to the same content
        once its own blocks are removed.  Matching on (payload, block) alone is
        not enough: the marker header is a static host constant, so a repeated
        /steer produces byte-identical blocks and an earlier row — or an earlier
        occurrence on THIS row — would vouch for a later one (see the module
        note on _OOB_MESSAGE_BLOCK_RE).

        Only positives are memoised — a negative must stay re-checkable, because
        the very next ingest is what makes the row durable.  Every failure path
        returns False (no strip), which is the duplicate-over-loss direction.
        """
        if not blocks:
            return True
        # No unique row identity, no proof.  Callers default a missing
        # ``tool_call_id`` to "", so every ID-less row collapses onto that one
        # key: an earlier ID-less row reducing to the same payload would satisfy
        # the occurrence check for a block arriving fresh on a LATER ID-less row,
        # strip it, collapse that row onto its stored pre-steer copy, and advance
        # the cursor past the only copy of the user's instruction.  Fail closed —
        # the cost is a duplicate, the alternative is silent loss.
        if not tool_call_id:
            return False
        detached = store is not None
        session_id = str((getattr(self, "_session_id", "") if session_id is None else session_id) or "")
        store = getattr(self, "_store", None) if store is None else store
        if not session_id or store is None:
            return False
        pending = None if detached else getattr(self, "_pending_ingest_frontier", None)
        cache = set() if detached else (pending.oob_rows if pending is not None and hasattr(pending, "oob_rows") else getattr(
            self, "_out_of_band_durable_rows", None))
        if cache is None:
            cache = set()
            self._out_of_band_durable_rows = cache
        # Digest the row identity rather than holding whole tool outputs: the
        # memo only needs to answer "proven before?", and a positive is permanent.
        key = hashlib.sha256(
            "\x00".join((session_id, tool_call_id, stripped, *blocks)).encode("utf-8")
        ).hexdigest()
        if key in cache:
            return True
        try:
            rows = store.get_session_tail(session_id, limit=_OOB_DURABILITY_SCAN_LIMIT)
        except Exception:
            return False
        for row in rows or ():
            if str(row.get("tool_call_id") or "") != tool_call_id:
                continue
            stored_content = normalize_content_value(row.get("content")) or ""
            if _OOB_MESSAGE_BLOCK_MARKER not in stored_content:
                continue
            # Count-aware, not membership: the same /steer sent twice while one
            # tool result is active appends two byte-identical blocks, and a
            # containment test would let the single stored occurrence vouch for
            # both.  The stored row proves an occurrence only when it carries at
            # least as many copies of that block as are being stripped; a
            # surplus incoming copy is new user text and keeps the row distinct.
            stored_counts = Counter(_OOB_MESSAGE_BLOCK_RE.findall(stored_content))
            if any(
                stored_counts[block] < count for block, count in Counter(blocks).items()
            ):
                continue
            if _OOB_MESSAGE_BLOCK_RE.sub("", stored_content).rstrip() != stripped:
                continue
            cache.add(key)
            return True
        return False

    def _strip_out_of_band_blocks_for_identity(
        self,
        content: str,
        *,
        stored_row: bool,
        tool_call_id: str = "",
        store=None, session_id=None,
    ) -> str:
        """Remove out-of-band user blocks from a replay identity when sound.

        Stripping is sound only for a row with a unique identity — its
        ``tool_call_id``.  A stored row carrying one is always safe to strip: it
        IS the durable copy.  An incoming row carrying one is stripped only when
        the store already holds THAT row with these same blocks; a block the
        store has never seen at that position is real user content arriving for
        the first time and must keep the row distinct so it gets ingested.

        A row with no ``tool_call_id`` is stripped on NEITHER side.  Suppressing
        the strip only on the incoming side would leave such a row permanently
        unreconcilable — the stored copy would reduce to its pre-steer text while
        every replay kept the block — so each turn would mismatch and re-ingest
        the whole session.  Keeping the block on both sides converges instead:
        identical rows match, and a row whose stored copy predates the block
        still differs from it, so the new instruction is ingested.
        """
        if _OOB_MESSAGE_BLOCK_MARKER not in content:
            return content
        if not tool_call_id:
            return content
        stripped = _OOB_MESSAGE_BLOCK_RE.sub("", content).rstrip()
        if stored_row:
            return stripped
        blocks = tuple(_OOB_MESSAGE_BLOCK_RE.findall(content))
        if not blocks or not self._out_of_band_blocks_are_durable_for_row(
            tool_call_id=tool_call_id,
            stripped=stripped,
            blocks=blocks,
            **(dict(store=store, session_id=session_id) if store is not None else {}),
        ):
            return content
        return stripped

    def _has_durable_persisted_output_replay_identity(self, msg: Dict[str, Any]) -> bool:
        role = str(msg.get("role") or "unknown")
        content = normalize_content_value(msg.get("content")) or ""
        if role != "tool" or not _is_hermes_persisted_output_marker(content):
            return False
        expected_chars = _expected_persisted_output_chars(content)
        persisted_output_source_path = _persisted_output_saved_path(content)
        persisted_output_preview_sha256, allow_redacted_preview_match = self._persisted_output_marker_replay_proof(content)
        if (
            expected_chars is None
            or not persisted_output_source_path
            or not persisted_output_preview_sha256
        ):
            return False
        recovered_with_stat = recover_hermes_persisted_output_with_file_stat(content, hermes_home=self._hermes_home)
        if recovered_with_stat is None:
            return False
        require_live_file_freshness = True
        durable_content = find_externalized_tool_result_content_for_call(
            tool_call_id=str(msg.get("tool_call_id") or ""),
            session_id=str(msg.get("session_id") or self._session_id or ""),
            expected_chars=expected_chars,
            persisted_output_source_path=persisted_output_source_path,
            persisted_output_preview_sha256=persisted_output_preview_sha256,
            require_persisted_output_file_not_newer=require_live_file_freshness,
            allow_redacted_preview_match=allow_redacted_preview_match,
            config=self._config,
            hermes_home=self._hermes_home,
        )
        if durable_content is None:
            return False
        if recovered_with_stat is not None:
            recovered_content, _file_stat = recovered_with_stat
            if not self._recovered_content_matches_durable_identity(recovered_content, durable_content):
                return False
        return True

    def _proof_replay_identity(
        self, msg: Dict[str, Any], strip_carrier: bool = True, *, allow_pruned_tool_alias: bool = True,
    ) -> tuple[str, str, str, str, str]:
        return _proof_user_identity(self._message_replay_identity(
            msg, strip_carrier=strip_carrier, allow_pruned_tool_alias=allow_pruned_tool_alias))

    def _replay_occurrences(self, messages, proof=None):
        """#488 (A2, F6): per POSITION of a COMPLETE list, (projection entry, replay identity) from
        its one projection. Folded lineage overrides only an occurrence the projection bound, or a
        row no descriptor can bind (a tool-call fold) (F1). The flag is False when no v4 proof is
        in force: rc4's identities apply (A5)."""
        proof = proof or self._active_emission_proof()
        v4 = isinstance(proof, Mapping) and proof.get("version") == 4
        projection, identities = self._occurrence_replay_identities(messages, proof if v4 else None)
        lineage = self._active_folded_tail_identity_overrides(messages)
        return [
            (entry, lineage.get(id(m), identity) if entry.generated_span is not None or not v4 or (
                m.get("tool_calls") or m.get("tool_call_id") or not isinstance(m.get("content"), str)
            ) else identity)
            for m, entry, identity in zip(messages, projection.entries, identities)
        ], v4

    def _proof_output_effective_digests(self) -> set:
        """Digests of the active proof's own effective output rows (F2): a merged composite maps to
        its remainder only when that remainder is one of them (a row Hermes merged behind the
        emitted one), never to an older row with the same bytes."""
        proof = getattr(self, "_compress_commit_proof", None) or {}
        digests = {_commit_proof_identity_digest(i) for i in (proof.get("output_effective") or ()) if i is not None}
        if not digests:
            try:
                digests = set((self._durable_commit_proof_payload() or {}).get("effective_sha256") or ())
            except Exception:  # malformed durable history: no remainder authority
                digests = set()
        return digests

    def _active_emission_proof(self):
        """The scoped v4 emissions in force: this process's, else the durable proof's."""
        try:
            local = getattr(self, "_last_emission_descriptors", None)
            if local:
                return local
            payload = self._durable_commit_proof_payload()
            retired = getattr(self, "_retired_durable_proof", None)
            return None if payload and retired is not None and payload.get("created_at") == retired else payload
        except Exception:  # malformed durable history: no proof, full identity everywhere
            return None

    def _retire_stale_durable_proof(self, messages) -> bool:
        """#671: True, and the durable proof retired for this process (identities read as with no proof), when
        it is one an adopted stub-first exit left stale: a v4 proof with no process-local descriptors, the list
        opens with an LCM-emitted head (the #524 rule, not a carrier) that is what a stub-first re-assembly emits
        (one pure verified summary row covering through the frontier, an LCM-note system row aside), no generated
        span the proof names prefixes any row, and its reading differs from the rc4 reading only at that head.
        Else False, also for a proof that cannot be read."""
        if getattr(self, "_last_emission_descriptors", None):
            return False  # a process-local proof is this process's own output
        try:
            payload = self._durable_commit_proof_payload()
            if not payload or payload.get("version") != 4 or payload.get("created_at") is None:
                return False
            if payload["created_at"] == getattr(self, "_retired_durable_proof", None):
                return False
            head, carrier = self._replay_head(messages, 0, int(self._last_compacted_store_id or 0))
            if not head or carrier or any(
                isinstance(item.get("generated_span_bytes"), int) and next(_emission_candidate_rows(
                    messages, item.get("role"), item["generated_span_bytes"], item.get("generated_span_sha256")), None)
                is not None
                for item in payload.get("emissions") or ()
            ):
                return False
            rows = [m for m in messages[:head] if m.get("role") != "system"]
            content = (normalize_content_value(rows[0].get("content")) or "") if len(rows) == 1 else ""
            end, parts = self._verified_lcm_summary_prefix(content)
            if end is None or content[end:].strip() or self._dag.coverage_end(parts) != int(
                    self._last_compacted_store_id or 0):
                return False  # an older or partial summary, or a row ahead of it: no stub-first head
            if self._occurrence_replay_identities(messages, payload)[1][head:] != (
                    self._occurrence_replay_identities(messages, None)[1][head:]):
                return False
        except Exception:  # malformed durable history: nothing to retire, the batch is persisted as before
            return False
        self._retired_durable_proof = payload["created_at"]
        return True

    def _occurrence_replay_identities(self, messages, proof, projection=None, *, restore_objective=False):
        """#488: per occurrence of the COMPLETE list, from its one projection: None for a proven
        emitted scaffold, the remainder of a proven emitted prefix, else FULL identity. Legacy,
        unmatched or ambiguous descriptors project nothing, so those rows keep full identity."""
        projection = projection or _project_emitted_occurrences(messages, proof=proof)
        # #1385: salvage never clears the newest two tool outputs. Decide once by
        # position in the COMPLETE list, before any candidate prefix/tail is sliced.
        recent_tools = _hermes_salvage_protected_positions(messages)
        if not isinstance(proof, Mapping) or proof.get("version") != 4:
            # No v4 proof in force (never compacted, legacy v2/v3): the rc4 contract (A5), except that
            # an objective scaffold is skipped only as the exact emitted head (F3').
            return projection, [
                None if self._is_verified_replay_scaffold_message(m) and self._legacy_objective_head(m) is None
                else self._message_replay_identity(m, allow_pruned_tool_alias=i not in recent_tools)
                for i, m in enumerate(messages)
            ]
        restored = self._restored_objective_index(messages, proof) if restore_objective else None
        identities = []
        for index, (message, entry) in enumerate(zip(messages, projection.entries)):
            if index == restored:
                identities.append(None)
                continue
            content = None if entry.generated_span is None else entry.effective_identity[1]
            if content is not None and entry.retained_source is None and entry.kind != "carrier":
                # A standalone summary/objective occurrence sits where it was returned or, merged by
                # the host, further left; a matching row past that is authored (N6): full identity.
                content = content[2:] if content.startswith("\n\n") else content
                if entry.output_index is None or projection.offset + index > entry.output_index:
                    content = None
            if (content is not None and not content.strip()) or content is None and (  # descriptor-less
                self._is_replayed_context_scaffold_message(message)  # host scaffold: LCM note, task list
                and (message.get("role") == "system" or self._is_preserved_todo_context_message(message))
            ):
                identities.append(None)
                continue
            projected = message if content is None else {**message, "content": content}
            identities.append(self._message_replay_identity(
                projected, strip_carrier=False, allow_pruned_tool_alias=index not in recent_tools))
        return projection, identities

    def _legacy_objective_head(self, message) -> Optional[str]:
        """F3' (#488, legacy proof window): the emitted objective head (objective, then DAG-verified
        summary parts; todo annotation cut) when ``message`` carries any other suffix after it (the
        host merged a new row in): that row keeps full identity and is stored whole. Else None."""
        content = (normalize_content_value(message.get("content")) or "").lstrip()
        if not content.startswith(_PRESERVED_OBJECTIVE_CONTEXT_PREFIX):
            return None
        todo = content.find(_PRESERVED_TODO_CONTEXT_PREFIX)
        if todo > 0:  # cut the annotation span only: a row merged behind it is a suffix (#516)
            tail = content[_todo_annotation_span(content, todo):]
            rest = tail[2:] if tail.startswith("\n\n") else tail  # one host delimiter, never user newlines
            content = content[:todo].rstrip() + ("\n\n" + rest if rest.strip() else "")
        pos = content.find("\n\n---\n\n")
        while pos != -1:
            end = self._verified_lcm_summary_prefix_end(content[pos + 7:])
            if end is not None:  # an objective-only head has nothing to verify: rc4's skip
                return content[: pos + 7 + end] if content[pos + 7 + end:].strip() else None
            pos = content.find("\n\n---\n\n", pos + 7)
        return None

    def _stored_row_forms(self, row: Dict[str, Any], *, store=None, hermes_home=None, session_id=None, conversation_id=None) -> set:
        """A stored row's admissible identities: exact and its host-rewrite override form."""
        forms = (self._message_replay_identity(row, stored_row=True, with_host_rewrite=h,
                 store=store, hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id) for h in (False, True))
        forms = set(forms)
        if row.get("content") == _HERMES_PRUNED_TOOL_PLACEHOLDER:
            forms.add(self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False,
                **(dict(store=store, hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id) if store is not None else {})))
        return forms

    def _replay_row_admits(self, message, row: Dict[str, Any], *, carrier: bool = False) -> bool:
        """A replayed message is a stored row's exact or override form; a DAG-verified carrier by its
        glued row. The #457 resume's form of the #524 term's per-row check (same identity, forms)."""
        return self._message_replay_identity(message, strip_carrier=carrier) in self._stored_row_forms(row)

    def _anchor_row_admits(self, live_identity, row: Dict[str, Any]) -> bool:
        """messages[1] is bound by position to the retained row: its stored or override
        form, or either up to edge whitespace -- never across a lossy redaction (#498)."""
        forms = self._stored_row_forms(row)
        return live_identity in forms or not _has_lossy_redacted_identity(live_identity) and any(
            not _has_lossy_redacted_identity(form) and _proof_user_identity(form) == _proof_user_identity(live_identity)
            for form in forms
        )

    def _host_rewrite_state(self, *, store=None):
        """Per bound store: watch {store_id: (identity, stored content, [objects])},
        overrides {store_id: payload or None}."""
        if store is not None and store is not self._bound_store_unopened():
            return store.__dict__.setdefault("_detached_host_rewrite_state", ({}, {}))
        store = self._store if store is None else store  # a passed store never opens storage (#2152)
        if getattr(self, "_host_rewrite_store", None) is not store:
            self._host_rewrite_store, self._host_rewrite_watch, self._host_rewrite_overrides = store, {}, {}
        return self._host_rewrite_watch, self._host_rewrite_overrides

    def _load_host_rewrite_overrides(self, rows, *, store=None) -> None:
        """Batch-load the overrides of the stored user rows a matcher is about to read."""
        overrides = self._host_rewrite_state(store=store)[1]
        wanted = {store_id for store_id in (int(row.get("store_id") or 0) for row in rows if row.get("role") == "user")
                  if store_id and store_id not in overrides}  # never copy the whole cache per row (#581 cost)
        if wanted:
            keys = {f"{_HOST_REWRITE_IDENTITY_METADATA_PREFIX}:{store_id}": store_id for store_id in wanted}
            found = (self._store if store is None else store).read_metadata_json_many(list(keys))
            overrides.update({store_id: found.get(key) for key, store_id in keys.items()})
            self._bound_host_rewrite_overrides(wanted, store=store)

    def _bound_host_rewrite_overrides(self, keep, *, store=None) -> None:
        """Evict the oldest cached overrides past the cap, never those this call loaded or set."""
        overrides = self._host_rewrite_state(store=store)[1]
        excess = len(overrides) - _HOST_REWRITE_OVERRIDE_CACHE_CAP
        for store_id in [key for key in overrides if key not in keep][: max(0, excess)]:
            del overrides[store_id]

    def _host_rewrite_override_content(self, row: Dict[str, Any], *, store=None) -> Optional[str]:
        """The host form's protected content, while the stored content is unchanged."""
        self._load_host_rewrite_overrides([row], **(dict(store=store) if store is not None else {}))
        override = self._host_rewrite_state(store=store)[1].get(int(row.get("store_id") or 0))
        stored = normalize_content_value(row.get("content")) or ""
        if isinstance(override, dict) and override.get("stored_sha256") == hashlib.sha256(stored.encode()).hexdigest():
            return override.get("content") if isinstance(override.get("content"), str) else None
        return None

    @staticmethod
    def _canonical_host_view(raw):
        messages = canonical_value(raw)
        if messages is raw:
            return messages, {}
        pairs = tuple((original, clean) for original, clean in zip(raw, messages) if original is not clean)
        return messages, {"host_pairs": pairs}

    def _list_binding(self) -> tuple:
        """The chat that a list from the host belongs to."""
        return self._session_id, self._conversation_id, self._pressure_yield_reset_epoch

    def _with_send_times_as_stored(self, messages, host_pairs=(), budget=None):
        """(the bound chat's list as LCM reads it, its ``host_pairs``): a user row's send time as its stored row has it (#3774).

        Hermes (``gateway.message_timestamps``) shows a send time before a user row in the turn it is sent in and in a
        chat it loads, and takes it off when that turn ends. It is one row either way, so it is read as it is stored: a
        stored row of this chat with its very clock and its words, with the time or without. Each stored row is one row
        of the list, and any other row stays as it is shown. A time before LCM's own block goes, or the block would be
        the person's words, unless an older version stored it that way. A block alone is never read with a time.
        The ``budget`` of a compaction gets the way back. The chat is checked last, so nothing here can go into another."""
        bound, read = self._list_binding(), {}
        try:
            shown, sent = messages if bound[0] and shows_send_times() else (), {}
            of_parts = {_clock(message) for message in shown if message.get("role") == "user" and type(message.get("content")) is not str}
            for index, message in enumerate(shown):
                if (row := _sent_row(message)) is not None:
                    sent.setdefault(row[0], []).append((index, row[1]))
            stored = self._store.find_user_texts_at(bound[1], bound[0], [*sent]) if sent else {}
            proof, file_text = lru_cache(maxsize=None)(self._active_emission_proof), lru_cache(maxsize=None)(self._user_text_in)
            for clock, rows in sent.items():
                texts = [text for text in stored.get(clock, ()) if clock not in of_parts or not _can_be_parts(text)]
                if texts == [text for _index, text in rows] or not (prefix := host_send_time(messages[rows[0][0]]["timestamp"])):
                    continue  # all of them are stored as they are shown, or the host shows no time for this clock
                known = self._stored_texts_in_order(rows, texts, prefix, file_text)
                for index, text in rows:
                    timed, kept = text.startswith(prefix), known.get(index)
                    if kept is None:  # a new row: only the time before LCM's own block goes
                        kept = text[len(prefix):] if timed and self._behind_own_block(text[len(prefix):], proof) is not None else text
                    elif not timed and not kept.startswith(prefix):
                        kept = text  # no time here and in the store: left to the match of the rows, as in a list that never had one
                    if kept != text and (timed or self._behind_own_block(text, proof) != ""):  # the block alone never gets a time
                        read[index] = _with_text(messages[index], text, kept)
        except Exception as exc:  # no store or no host to ask proves nothing: the rows stay as they are shown
            logger.debug("LCM could not look up the send times of stored rows: %s", type(exc).__name__)
            read = {}
        rows = [read.get(index, message) for index, message in enumerate(messages)] if read else messages
        if read:
            raw = {id(clean): original for original, clean in host_pairs}
            host_pairs = tuple((raw.get(id(message), message), row) for message, row in zip(messages, rows)
                               if row is not message or id(message) in raw)
            if budget is not None:
                budget.as_shown = self._way_back(messages, rows)
        if self._list_binding() != bound:
            raise SessionRebound("LCM was bound to another session while this list was read; try again")
        return rows, host_pairs

    @staticmethod
    def _as_compress_read_it(messages, proof):
        """The list that the host gave to compress(), read as it was read there. It ends the chat with that list."""
        read = (proof or {}).get("input_read") or {}
        return [_with_text(message, *read[index])
                if index in read and type(message.get("content")) is str and message["content"] == read[index][0] else message
                for index, message in enumerate(messages)] if read else messages

    @staticmethod
    def _way_back(messages, rows):
        """How compress() hands rows back: a row with the clock and the text of one of ``rows`` gets the text that one has in
        ``messages``, the same list as the host shows it. LCM's own rows stay as LCM wrote them. Of equal rows the last ones
        are left, and what the host added for the model can tell them apart."""
        def added(row):
            return api if type(api := row.get("api_content")) is str else None

        shown = {}
        for message, row in zip(messages, rows):
            if (read := _sent_row(row)) is not None:
                shown.setdefault(read, []).append((added(row), message))

        def as_shown(result):
            left, out = {}, list(result)
            for index in range(len(out) - 1, -1, -1):
                row = out[index]
                if (read := _sent_row(row)) not in shown:
                    continue
                if read not in left:
                    left[read] = [*shown[read]]
                if not (equal := left[read]):
                    continue
                at = next((at for at in range(len(equal) - 1, -1, -1) if equal[at][0] == added(row)), None)
                alike, (_added, message) = at is not None, equal.pop(-1 if at is None else at)
                if (text := message.get("content")) != read[1]:
                    out[index] = ({**row, "content": text, "api_content": message["api_content"]}
                                  if alike and added(row) is not None else _with_text(row, read[1], text))
            return out

        return as_shown

    @staticmethod
    def _stored_texts_in_order(rows, texts, prefix, file_text) -> dict:
        """{index: the text of its stored row} for the user rows ``[(index, text)]`` of one clock and the stored ``texts`` of
        it, a long one as its file has it. ``prefix``: the time that the host shows for the clock. Hermes loads a text without
        the whitespace at its edges and then puts the time in front, so a stored row is the same one when only those two
        differ. Rows with the same words go in order. More of them here than there: the last ones are new. Fewer: the first
        ones left the list, or those that differ more. As many: they are the same ones. If one of them left the list and
        another was sent in the same second, nothing here tells the two apart, and the new one is taken for the old one."""
        def bare(text):
            return text[len(prefix):] if text.startswith(prefix) else text

        def words(text):  # a text of blanks alone is known by them
            return bare(text).strip() or bare(text)

        here, there, long, taken, found = {}, {}, set(), set(), {}
        for index, text in rows:
            here.setdefault(words(text), []).append((index, text))
        for place, text in enumerate(texts):
            there.setdefault(words(text), []).append((place, text))
            others = [len(said) for said in here if said != words(text)] if "[Externalized " in text else ()
            if others and (whole := ReconcileMixin._text_in_files(text, file_text, min(others).__le__)) is not None:
                there.setdefault(words(whole), []).append((place, whole))
                long.add(words(whole))
        for said in sorted(here, key=lambda said: said not in long):  # a pasted pointer does not get the row of the long text
            same, left = here[said], [row for row in there.get(said, ()) if row[0] not in taken]
            for before in range(min(len(same), len(left)) - 1, -1, -1):  # from the last one; those before it need a row each
                index, text = same[before]
                room = range(len(left) - 1, before - 1, -1)
                at = next((at for alike in (text.__eq__, lambda whole: bare(whole) == bare(text)) for at in room
                           if alike(left[at][1])), room[0])
                place, found[index] = left[at]
                taken.add(place)
                del left[at:]
        return found

    @staticmethod
    def _text_in_files(kept, file_text, fits) -> Optional[str]:
        """The text of the stored user row ``kept`` that points to a file with it, or to files with the long parts of it. None
        for any other row and for a text whose length does not ``fits``: no file is read for that one. ``file_text(ref,
        *kinds)``: what the file of a user row of this chat holds, or None."""
        if whole := _USER_TEXT_RE.match(kept):
            return (file_text(extract_externalized_ref(kept), "raw_payload", "media_payload")
                    if fits(int(whole[1])) and is_externalized_placeholder(kept) else None)
        parts = list(_USER_TEXT_PART_RE.finditer(kept))
        if (not parts or not fits(len(kept) + sum(int(part[1]) - len(part[0]) for part in parts))
                or any(file_text(part[2], "ingest_payload") is None for part in parts)):
            return None
        return _USER_TEXT_PART_RE.sub(lambda part: file_text(part[2], "ingest_payload"), kept)

    def _user_text_in(self, ref, *kinds) -> Optional[str]:
        """What the file holds, when LCM wrote it for a user row of this chat. A person can paste a pointer to any other."""
        payload = load_externalized_payload(ref, config=self._config, hermes_home=self._hermes_home) or {}
        ours = (payload.get("kind") in kinds and payload.get("role") == "user"
                and payload.get("session_id") == self._session_id)
        return payload["content"] if ours and isinstance(payload.get("content"), str) else None

    def _behind_own_block(self, text, proof) -> Optional[str]:
        """What is behind LCM's own block at the start of this text, "" for the block alone. None when no block is there.
        The block: summaries of this chat, checked against their nodes, alone or behind the objective; else what the last
        compaction noted as its own (the objective alone, the overflow note)."""
        end = self._verified_lcm_summary_prefix_end(text)
        objective = text.startswith(_PRESERVED_OBJECTIVE_CONTEXT_PREFIX)
        if end is None and objective:  # only the first summary behind it is looked up
            at = next((part.end() for part in re.finditer("\n\n---\n\n", text)
                       if self._LCM_SUMMARY_PART_HEADER_RE.match(text, part.end())), None)
            if at is not None and (behind := self._verified_lcm_summary_prefix_end(text[at:])) is not None:
                end = at + behind
        if end is None and (objective or text.startswith("[LCM overflow recovery] ")):
            [entry] = _project_emitted_occurrences([{"role": "user", "content": text}], proof=proof()).entries
            end = None if entry.generated_span is None else len(entry.generated_span)
        if end is None or end < len(text) and not text.startswith("\n\n", end):
            return None  # nothing is ours, or it goes on where ours would end: a person's text that begins like it
        return text[end:].strip()

    def _watch_stored_user_rows(self, stored, host_pairs=()) -> None:
        """Remember the user rows this process just stored: (object, store_id, identity, content)."""
        watch = self._host_rewrite_state()[0]
        originals = {id(copy): raw for raw, copy in host_pairs}
        for message, protected, store_id in stored:
            if message.get("role") == "user":
                content = normalize_content_value(protected.get("content")) or ""
                objects = [message, originals[id(message)]] if id(message) in originals else [message]
                watch[int(store_id)] = (self._message_replay_identity(message), content, objects)
        for store_id in sorted(watch)[:-8]:  # bounded: a rewrite follows its store within the turn
            del watch[store_id]

    def _rekey_host_rewrite_watch(self, messages, result, host_pairs=()) -> None:
        """compress() returns copies: also watch the unique output copy of a watched row."""
        watch = self._host_rewrite_state()[0]
        present = {id(message) for message in messages} | {id(raw) for raw, _ in host_pairs}
        if not isinstance(result, list) or not any(id(o) in present for _i, _c, objs in watch.values() for o in objs):
            return
        identities = [self._message_replay_identity(canonical_value(message)) for message in result]
        inputs = Counter(self._message_replay_identity(message) for message in messages)
        for identity, _content, objects in watch.values():
            # Only an unambiguous input occurrence transfers to its unique output copy.
            copies = [message for message, other in zip(result, identities) if other == identity]
            unambiguous = inputs[identity] == 1 and any(id(o) in present for o in objects) and len(copies) == 1
            if unambiguous and all(copies[0] is not o for o in objects):
                objects.append(copies[0])

    def _capture_host_rewrites(self, messages, host_pairs=()) -> None:
        """A host rewrote a user row LCM stored, in place, by edge whitespace only:
        record a store_id-keyed identity override. The stored row is never modified."""
        watch = self._host_rewrite_state()[0]
        if not watch:
            return
        present = {id(message): message for message in messages}
        # The canonical copies are aliases for this capture only. Keep the watch bounded.
        present.update((id(raw), copy) for raw, copy in host_pairs)
        for store_id, (identity, stored, objects) in list(watch.items()):
            message = next((present[id(o)] for o in objects if id(o) in present), None)
            live = self._message_replay_identity(message) if message is not None else identity
            if live == identity:
                continue
            if _proof_user_identity(live) != _proof_user_identity(identity):
                self._note_identity_anchor_version(store_id, message)  # #436 R6: a before/after observation
                del watch[store_id]
                continue
            try:  # best-effort: a failure keeps the watch for the next ingest, never blocks this one
                with self._ingest_evidence():
                    self._capture_host_rewrite(store_id, identity, stored, message)
            except Exception as exc:
                self._raise_ingest_busy(exc)
                logger.warning("LCM host-rewrite capture for store_id %s failed (%s); retrying next ingest",
                               store_id, type(exc).__name__)

    def _capture_host_rewrite(self, store_id, identity, stored, message) -> None:
        """Record one override; drop the watch only once it is durable or refused."""
        watch, overrides = self._host_rewrite_state()
        # Reuse the raw payload, no second file, when only edge whitespace differs (not for a picture's saved text).
        reuse = bool(extract_externalized_ref(stored)) and (
            _proof_user_identity(self._message_replay_identity(message)) == _proof_user_identity(identity))
        protected = {"content": stored} if reuse else protect_messages_for_ingest(
            [message], config=self._config, hermes_home=self._hermes_home, session_id=self._session_id,
            context_window_tokens=self._publish_ingest_context_window(),
        )[0]
        content = normalize_content_value(protected.get("content")) or ""
        if _has_lossy_sensitive_redaction(content) or _has_lossy_sensitive_redaction(stored):
            del watch[store_id]
            return  # a digest-less redaction is not identity
        raw = identity[1]  # the stripped edges keep the stored form's audit trail
        edges = [raw[: len(raw) - len(raw.lstrip())], raw[len(raw.rstrip()):]]
        digest = hashlib.sha256(stored.encode()).hexdigest()
        payload = {"version": 1, "content": content, "stripped": edges, "stored_sha256": digest}
        payload.update({"strip_payload": True} if reuse else {})
        key = f"{_HOST_REWRITE_IDENTITY_METADATA_PREFIX}:{store_id}"
        self._store.write_metadata_json([key], json.dumps(payload, sort_keys=True), skip_unchanged=True)
        del watch[store_id]  # only once the override is durable: a failed write retries next ingest
        overrides[store_id] = payload
        self._bound_host_rewrite_overrides({store_id})

    def _pruned_tool_output_identity(self, msg: Dict[str, Any], role: str, content: str, *,
                                     stored_row: bool = False, store=None, hermes_home=None, session_id=None, conversation_id=None) -> Optional[tuple]:
        """#773: the replay identity of the stored tool row a host-pruned tool row stands for, else None.

        Only a tool row whose whole content is the placeholder qualifies. The rows it can stand for are
        this session's tool rows with its tool_call_id, in a conversation its own conversation owns, with
        a compatible tool name (the same name, or no name on either side: WebUI rows carry none); two
        different names never match. The source is decided on those rows, in store order:

        - none at all, or the first one is itself the placeholder: no source. A placeholder that is the
          first output under its id is a genuine output, and a later full row reusing the id is
          another occurrence.
        - the candidates are the rows the salvage could have cleared: not the placeholder, a string
          output (not a canonical non-string representation) longer than the salvage's 200 characters.
          Those with the row's own tool name decide, else all of them.
          One replay identity among them: that row. None, or two different ones (a reused id): no
          source, so no placeholder is ever aliased to an occurrence it may not stand for; the row keeps
          its own identity and the batch persists as before (#259: visible duplication beats loss).

        With no source the row is new content and keeps its own identity. A placeholder copy an older
        release stored (``stored_row``: this session) is decided on the rows stored before it, so the
        host row, the copy and the source are one occurrence and a store already holding copies maps
        the host list as it did before. Stored rows are never changed."""
        target = {} if store is None else dict(store=store, hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id)
        call_id, store = str(msg.get("tool_call_id") or ""), getattr(self, "_store", None) if store is None else store
        session = getattr(self, "_session_id", None) if session_id is None else session_id
        if (role != "tool" or content != _HERMES_PRUNED_TOOL_PLACEHOLDER or not call_id or store is None
                or not session):
            return None
        before = None
        if stored_row:  # only a copy stored after its source in this session, never another session's row
            try:
                before = int(msg.get("store_id"))
            except (TypeError, ValueError):
                return None
            if str(msg.get("session_id") or "") != session:
                return None
            conversation = str(msg.get("conversation_id") or "").strip()
        else:
            conversation = str((getattr(self, "_conversation_id", None) if conversation_id is None else conversation_id) or "").strip()
        tool_name = str(msg.get("tool_name") or msg.get("name") or "")
        # Each row's identity is read hundreds of times per pass, so the rows are remembered per bound
        # store until a write, by this or another connection, may have changed them: an answer read
        # before the source (or a second output under the id) was stored is never reused after it.
        try:
            generation = store.write_generation()
        except Exception:  # an unreadable store proves nothing: the row keeps its own identity
            return None
        if not target and (getattr(self, "_pruned_tool_source_store", None) is not store
                or getattr(self, "_pruned_tool_source_generation", None) != generation):
            self._pruned_tool_source_store, self._pruned_tool_source_identities = store, {}
            self._pruned_tool_source_generation = generation
        known = {} if target else self._pruned_tool_source_identities
        key = (session, conversation, call_id, tool_name, _QUOTED_MARKS_AS_FILES.get())
        if key not in known:
            try:
                rows = store.find_session_tool_rows(session, call_id, conversation_id=conversation,
                                                    tool_name=tool_name)
            except Exception:  # an unreadable store proves nothing: the row keeps its own identity
                return None
            entries = []
            for row in rows:  # (store_id, is the placeholder, identity if the salvage could clear it, same name)
                text = str(row.get("content") or "")
                cleared = text == _HERMES_PRUNED_TOOL_PLACEHOLDER
                clearable = (not cleared and len(text) > _HERMES_PRUNE_MIN_CHARS
                             and not _is_stored_nonstring_content(text))
                entries.append((int(row["store_id"]), cleared,
                                self._message_replay_identity(row, stored_row=True, **target) if clearable else None,
                                str(row.get("tool_name") or "") == tool_name))
            known[key] = tuple(entries)
            if len(known) > _HOST_REWRITE_OVERRIDE_CACHE_CAP:  # FIFO-bounded
                del known[next(iter(known))]
        rows = [row for row in known[key] if before is None or row[0] < before]
        if not rows or rows[0][1]:
            return None
        candidates = [row for row in rows if row[2] is not None]
        candidates = [row for row in candidates if row[3]] or candidates
        return candidates[0][2] if len({row[2] for row in candidates}) == 1 else None

    def _message_replay_identity(
        self, msg: Dict[str, Any], *, stored_row: bool = False, with_host_rewrite: bool = False,
        strip_carrier: bool = True, allow_pruned_tool_alias: bool = True, store=None, hermes_home=None,
        session_id=None, conversation_id=None,
    ) -> tuple[str, str, str, str, str]:
        """The replay identity; a row whose identity reads no state is computed once per epoch (#2856).

        Remembered only for a ReconcileMixin (ingest_classifier binds this function into an adapter that is not
        one: it always computes) on a bound engine (no detached-store arguments), a live or stored row, no
        host-rewrite overlay, a plain dict, storage already open (a miss opens it as before), a key that builds
        and an empty gate. The memo is dropped when the config object, the session, the conversation, the Hermes
        home or the interpreter's integer-digit limit changes, and on overflow.
        Purity relies on the admitted path's helpers reading state only behind the gate's markers: a subclass or
        instance override of _generated_context_carrier_remainder or _survival_projection_source that reads
        state without a marker would need the memo bypassed."""
        uncached = ReconcileMixin._message_replay_identity_uncached
        if (with_host_rewrite or store is not None or hermes_home is not None
                or session_id is not None or conversation_id is not None or type(msg) is not dict
                or not isinstance(self, ReconcileMixin) or not getattr(self, "_storage_ready", True)):
            return uncached(self, msg, stored_row=stored_row, with_host_rewrite=with_host_rewrite,
                            strip_carrier=strip_carrier, allow_pruned_tool_alias=allow_pruned_tool_alias, store=store,
                            hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id)
        epoch = (id(getattr(self, "_config", None)), getattr(self, "_session_id", None),
                 getattr(self, "_conversation_id", None), getattr(self, "_hermes_home", None),
                 sys.get_int_max_str_digits())  # the digit limit decides which tool-call JSON strings parse
        # The key holds, by value, everything the body reads for an admitted row: the flags, the role string,
        # the normalised content (the body reads raw content only through normalize_content_value), the call id,
        # the tool calls (read by _survival_projection_source's mark scan and _stable_tool_calls_identity) and
        # the tool name (tool rows only). Not read on an admitted row: timestamp and message_uid (the survival
        # stamp check runs only on a projection mark), session_id and store_id (stored rows and persisted-output
        # proofs only), and ``name`` on other roles (a participant label, never part of the identity).
        # A stored row (``stored_row`` is in the key) reads, beyond these: its session_id and the bound one, the
        # Hermes home and the config, all only to restore ingest payload placeholders in the content and in every
        # string of the calls, dict keys included; the restore is the identity unless a string carries
        # _EXTERNALIZED_PLACEHOLDER_PREFIX, which the gate rejects (and json.loads of the content, a function of
        # the content and the digit limit). Its OOB strip and persisted-output branch run only on markers the
        # gate rejects, its carrier strip and projection lookup never run, and timestamp, store_id and
        # conversation_id are not read. So the key holds a stored row's identity inputs by value: any write that
        # changes them (content updated in place, a delete and re-insert under the same store id, rewritten
        # calls) changes the key. Writes to state an identity reads (payload files, DAG nodes, host-rewrite
        # overrides, out-of-band proofs, a pruned row's source) cannot change an admitted row's identity, because
        # the gate rejects every row that reads them; config, session, home and digit-limit changes drop the memo.
        try:
            names = _REPLAY_IDENTITY_STORED_FIELDS if stored_row else _REPLAY_IDENTITY_FIELDS
            fields = tuple(msg.get(name) for name in names)  # each field the key uses, read once
            key, _frozen = _replay_identity_memo_key(fields, strip_carrier, allow_pruned_tool_alias, stored_row)
            memo = getattr(self, "_replay_identity_memo", None)  # one plain instance attribute (no property)
            if memo is None or memo.epoch != epoch:
                memo = self._replay_identity_memo = _ReplayIdentityMemo(epoch)
            hit = memo.entries.get(key)
        except Exception:
            return uncached(self, msg, stored_row=stored_row, strip_carrier=strip_carrier,
                            allow_pruned_tool_alias=allow_pruned_tool_alias)
        if hit is not None and _replay_identity_stack_headroom() > _REPLAY_IDENTITY_MEMO_MIN_HEADROOM:
            return hit
        if _replay_identity_memo_gate(key[3], key[4], _frozen):
            # Not admitted: the body may read keys the memo key does not hold (a projection's timestamp, a
            # persisted marker's session id), so it computes on the ORIGINAL row.
            return uncached(self, msg, stored_row=stored_row, strip_carrier=strip_carrier,
                            allow_pruned_tool_alias=allow_pruned_tool_alias)
        # A miss computes on a private copy of the fields read above (plain JSON, so the copy is exact) and
        # remembers it under the copy's own key: a row another thread changes after the read can never store one
        # version's identity under the other's key. Nothing on the admitted path reads the row's object identity,
        # and on an admitted row the body reads no other field. It is remembered only if the digit limit held.
        try:
            fields = copy.deepcopy(fields)
            key, frozen_calls = _replay_identity_memo_key(fields, strip_carrier, allow_pruned_tool_alias, stored_row)
        except Exception:
            return uncached(self, msg, stored_row=stored_row, strip_carrier=strip_carrier,
                            allow_pruned_tool_alias=allow_pruned_tool_alias)
        result = uncached(self, dict(zip(names, fields)), stored_row=stored_row, strip_carrier=strip_carrier,
                          allow_pruned_tool_alias=allow_pruned_tool_alias)
        if sys.get_int_max_str_digits() == epoch[4] and not _replay_identity_memo_gate(key[3], key[4], frozen_calls):
            memo.remember(key, result, frozen_calls)
        return result

    def _message_replay_identity_uncached(
        self, msg: Dict[str, Any], *, stored_row: bool = False, with_host_rewrite: bool = False,
        strip_carrier: bool = True, allow_pruned_tool_alias: bool = True, store=None, hermes_home=None,
        session_id=None, conversation_id=None,
    ) -> tuple[str, str, str, str, str]:
        role = str(msg.get("role") or "unknown")
        content = normalize_content_value(msg.get("content")) or ""
        source = None if stored_row else self._survival_projection_source(msg, role, content, **(dict(store=store) if store is not None else {}))
        if source is not None:  # #582: a survival-fit projection is its source row, never a new occurrence
            return self._message_replay_identity(
                source, stored_row=True, strip_carrier=strip_carrier, allow_pruned_tool_alias=allow_pruned_tool_alias, **(dict(store=store, hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id) if store is not None else {}))
        pruned = (self._pruned_tool_output_identity(msg, role, content, stored_row=stored_row,
                    **(dict(store=store, hermes_home=hermes_home, session_id=session_id, conversation_id=conversation_id) if store is not None else {}))
                  if allow_pruned_tool_alias and content == _HERMES_PRUNED_TOOL_PLACEHOLDER else None)
        if pruned is not None:  # #773: likewise a host-pruned tool row (or its stored copy) is the row it cleared
            return pruned
        strip_payload = False
        # Opt-in: only occurrence/position-bound consumers read the override (#498).
        if stored_row and with_host_rewrite and role == "user":
            override_content = self._host_rewrite_override_content(msg, **(dict(store=store) if store is not None else {}))
            content = content if override_content is None else override_content
            override = self._host_rewrite_state(store=store)[1].get(int(msg.get("store_id") or 0))
            strip_payload = override_content is not None and bool(override.get("strip_payload"))
        # A host-merged LCM summary carrier (#483) is identified by the real row
        # glued behind its DAG-verified summary prefix. Stored rows keep FULL
        # identity (#488): a stored row is exactly what was durably written.
        carrier_rest = getattr(self, "_generated_context_carrier_remainder", None)
        if role == "user" and strip_carrier and not stored_row and callable(carrier_rest):
            glued_row = carrier_rest({"role": "user", "content": content})
            if glued_row is not None:
                content = glued_row
        # Strip volatile compaction scaffolding suffixes so identity matching
        # survives compression cycles.  The host appends a task-list annotation
        # to the last user message during context compression; the annotation
        # changes on every cycle (task statuses update), so including it in the
        # replay identity causes reconciliation to fail and triggers full
        # re-ingest of already-stored messages (duplication bug).  Only the
        # annotation SPAN is cut: a user row the host merged in behind it is
        # new content and keeps the identity distinct (#516).
        # Model-switch notifications are ephemeral host scaffolding: the
        # host prepends "[Note: model was just switched from X to Y...]"
        # to the user's message, then strips the prefix on the next turn.
        # The stored row keeps the prefix; the incoming row does not.
        # Strip ONLY the prefix (up to and including the closing "]" and
        # trailing newlines) so the user's actual content survives and
        # identity matching works across the switch boundary.
        content = _strip_volatile_host_scaffolding(content)
        # Out-of-band user messages appended mid-turn are delivery scaffolding
        # ONLY once THIS row is durable with them: the stored row carries them
        # and the replayed row does not, or vice versa.  Stripping a block this
        # row's stored copy has never carried would collapse a genuine new user
        # instruction onto an older row and drop it — see the module note on
        # _OOB_MESSAGE_BLOCK_RE.
        content = self._strip_out_of_band_blocks_for_identity(
            content,
            stored_row=stored_row,
            tool_call_id=str(msg.get("tool_call_id") or ""),
            **(dict(store=store, session_id=session_id) if store is not None else {}),
        )
        if (
            role == "tool"
            and _is_hermes_persisted_output_marker(content)
            and bool(getattr(self._config, "large_output_externalization_enabled", True))
        ):
            expected_chars = _expected_persisted_output_chars(content)
            persisted_output_source_path = _persisted_output_saved_path(content)
            persisted_output_preview_sha256, allow_redacted_preview_match = self._persisted_output_marker_replay_proof(content)
            durable_content = None
            recovered_with_stat = recover_hermes_persisted_output_with_file_stat(content, hermes_home=self._hermes_home if hermes_home is None else hermes_home) if not stored_row else None
            recovered_content = recovered_with_stat[0] if recovered_with_stat is not None else None
            recovered_identity_content = None
            if recovered_content is not None:
                recovered_identity_content = normalize_content_value(
                    redact_sensitive_value(
                        recovered_content,
                        self._config,
                        parse_json_strings=False,
                    )
                )
            require_live_file_freshness = recovered_with_stat is not None

            def live_file_generation_identity() -> str:
                try:
                    live_stat = Path(str(persisted_output_source_path)).stat()
                    return (
                        "[LCM persisted-output live file: "
                        f"path={persisted_output_source_path}; "
                        f"mtime_ns={live_stat.st_mtime_ns}; "
                        f"chars={expected_chars}]"
                    )
                except OSError:
                    return (
                        "[LCM persisted-output live file: "
                        f"path={persisted_output_source_path}; "
                        f"chars={expected_chars}]"
                    )

            if (
                not stored_row
                and expected_chars is not None
                and persisted_output_source_path
                and persisted_output_preview_sha256
                and recovered_with_stat is not None
            ):
                durable_content = find_externalized_tool_result_content_for_call(
                    tool_call_id=str(msg.get("tool_call_id") or ""),
                    session_id=str(msg.get("session_id") or (self._session_id if session_id is None else session_id) or ""),
                    expected_chars=expected_chars,
                    persisted_output_source_path=persisted_output_source_path,
                    persisted_output_preview_sha256=persisted_output_preview_sha256,
                    require_persisted_output_file_not_newer=require_live_file_freshness,
                    allow_redacted_preview_match=allow_redacted_preview_match,
                    config=self._config,
                    hermes_home=self._hermes_home if hermes_home is None else hermes_home,
                )
            if durable_content is not None and (
                recovered_content is None or self._recovered_content_matches_durable_identity(recovered_content, durable_content)
            ):
                content = durable_content
            elif recovered_content is not None:
                stale_durable_content = find_externalized_tool_result_content_for_call(
                    tool_call_id=str(msg.get("tool_call_id") or ""),
                    session_id=str(msg.get("session_id") or (self._session_id if session_id is None else session_id) or ""),
                    expected_chars=expected_chars,
                    persisted_output_source_path=persisted_output_source_path,
                    persisted_output_preview_sha256=persisted_output_preview_sha256,
                    allow_redacted_preview_match=allow_redacted_preview_match,
                    config=self._config,
                    hermes_home=self._hermes_home if hermes_home is None else hermes_home,
                )
                if (
                    stale_durable_content is not None
                    and self._recovered_content_matches_durable_identity(recovered_content, stale_durable_content)
                    and not _has_lossy_sensitive_redaction(stale_durable_content)
                    and not _has_lossy_sensitive_redaction(recovered_identity_content)
                ):
                    content = stale_durable_content
                elif stale_durable_content is not None:
                    content = live_file_generation_identity()
                elif recovered_with_stat is not None:
                    # #2521: v0.29.2 stored spillover markers bare. Keep that
                    # identity only for an exact stored counterpart; occurrence
                    # matching still consumes each durable row at most once.
                    def legacy_tool_rows():
                        try:
                            return (self._store if store is None else store).find_session_tool_rows(
                                str(msg.get("session_id") or (self._session_id if session_id is None else session_id) or ""),
                                str(msg.get("tool_call_id") or ""),
                                conversation_id=str((self._conversation_id if conversation_id is None else conversation_id) or ""),
                                tool_name=str(msg.get("tool_name") or msg.get("name") or ""),
                            )
                        except Exception:  # an unreadable store proves nothing: the row keeps its own identity
                            return ()

                    def legacy_keep():
                        home = self._hermes_home if hermes_home is None else hermes_home
                        rows = list(legacy_tool_rows())
                        try:
                            return (
                                (_safe_temp_hermes_results_file(Path(persisted_output_source_path))
                                 or _safe_hermes_spillover_file(Path(persisted_output_source_path), home)) is not None
                                and any(self._bare_marker_identity(row["content"],
                                            session_id=str(row.get("session_id") or ""), hermes_home=hermes_home)
                                        == self._bare_marker_identity(msg.get("content"),
                                            session_id=str(msg.get("session_id") or (self._session_id if session_id is None else session_id) or ""),
                                            hermes_home=hermes_home)
                                        for row in rows))
                        except Exception:  # nothing raised by the bare compare leaves it: main's keep
                            return (_safe_hermes_spillover_file(Path(persisted_output_source_path), home) is not None
                                    and any(row["content"] == msg.get("content") for row in rows))

                    legacy_spillover = durable_content is None and legacy_keep()
                    if not legacy_spillover:
                        content = _add_inline_persisted_output_generation_metadata(
                            _add_inline_persisted_output_identity_metadata(
                                content,
                                _persisted_output_marker_identity_digest(content),
                            ),
                            recovered_with_stat[1],
                        )
                elif recovered_identity_content is not None:
                    content = recovered_identity_content
        tool_calls = msg.get("tool_calls")
        if stored_row:
            session_id = str(msg.get("session_id") or (self._session_id if session_id is None else session_id) or "")
            content = self._restore_ingest_payload_placeholders_in_content_identity(
                content,
                session_id=session_id, **(dict(hermes_home=hermes_home) if hermes_home is not None else {}),
            )
            tool_calls = self._restore_ingest_payload_placeholders_in_value(tool_calls, session_id=session_id,
                **(dict(hermes_home=hermes_home) if hermes_home is not None else {}))
        # Only a mark that stands alone is the file it names. A text or a message in parts that quotes a mark is its own
        # message: read as the file, it would share one identity with every other message that quotes the same mark.
        ref = extract_externalized_ref(content)
        if strip_payload and ref and not _mark_stands_alone(content):
            content = content.strip()  # the reused text of a row whose edges Hermes trimmed
        if ref and "quarantined_assistant_output" not in content and (_mark_stands_alone(content) or _QUOTED_MARKS_AS_FILES.get()):
            payload = load_externalized_payload(
                ref,
                config=self._config,
                hermes_home=self._hermes_home if hermes_home is None else hermes_home,
            )
            if payload is not None and isinstance(payload.get("content"), str):
                content = payload["content"].strip() if strip_payload else payload["content"]
                if role == "user" and content.startswith("[{") and "\n" not in content:
                    content = _strip_volatile_host_scaffolding(content)  # parts: Hermes' task list is one of them, as in the list
        tool_calls_identity = self._stable_tool_calls_identity(tool_calls)
        # WHICH TOOL RAN is part of a tool row's identity. A tool result
        # carries no ``tool_calls``, so without the name the only distinguishing
        # components are the content and the ``tool_call_id`` -- and LCM does
        # not get to assume an id is minted once (see ``stored_tool_identities``
        # below). A host that re-issues an id for a DIFFERENT tool returning the
        # same innocuous result would otherwise exact-match a durable window and
        # the new invocation would be skipped as replay. The store persists the
        # name in ``messages.tool_name`` and hosts send it under the same key, so
        # both sides of every comparison carry it; ``name`` is accepted too
        # because that is how ``MessageStore.to_openai_msg`` spells it when a
        # durable row goes back out to the host. Restricted to tool rows:
        # ``name`` on other roles is a participant label, not an execution
        # identity.
        # Pinned by ``test_tool_window_replay_requires_tool_identity``.
        tool_name_identity = (
            str(msg.get("tool_name") or msg.get("name") or "") if role == "tool" else ""
        )
        return (
            role,
            content,
            str(msg.get("tool_call_id") or ""),
            tool_calls_identity,
            tool_name_identity,
        )

    def _replay_snapshot_digest(
        self,
        messages: List[Dict[str, Any]],
        *,
        require_lcm_system_note: bool,
    ) -> str:
        """Fingerprint an eligible compacted snapshot for one proof source.

        Engine-assembled proof remains anchored by BOTH the generated LCM
        system note and a generated summary scaffold. Session-end full-history
        proof may accept a summary-only snapshot because hosts can drop the
        system note, but that weaker proof lives in a separate namespace and is
        consumed only by the explicitly marked session-end path.
        """
        has_lcm_system_note = any(
            str(message.get("role") or "") == "system"
            and "[Note: This conversation uses Lossless Context Management (LCM)." in (
                normalize_content_value(message.get("content")) or ""
            )
            and "Earlier turns have been compacted into hierarchical summaries below." in (
                normalize_content_value(message.get("content")) or ""
            )
            for message in messages
        )
        has_generated_summary = any(
            str(message.get("role") or "") != "system"
            and "[Expand for details:" in (normalize_content_value(message.get("content")) or "")
            and bool(
                re.search(
                    r"\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node \d+\)\]",
                    normalize_content_value(message.get("content")) or "",
                )
            )
            for message in messages
        )
        if not has_generated_summary or (require_lcm_system_note and not has_lcm_system_note):
            return ""
        recent_tools = _hermes_salvage_protected_positions(messages)
        identities = [list(self._message_replay_identity(message, allow_pruned_tool_alias=i not in recent_tools))
                      for i, message in enumerate(messages)]
        payload = json.dumps(
            {"version": 1, "messages": identities},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _compacted_active_replay_snapshot_digest(
        self,
        messages: List[Dict[str, Any]],
    ) -> str:
        """Fingerprint engine-assembled context using the stronger anchor."""
        return self._replay_snapshot_digest(messages, require_lcm_system_note=True)

    def _session_end_replay_snapshot_digest(
        self,
        messages: List[Dict[str, Any]],
    ) -> str:
        """Fingerprint summary-only full history for session-end proof only."""
        return self._replay_snapshot_digest(messages, require_lcm_system_note=False)

    def _native_recovery_replay_snapshot_digest(
        self,
        messages: List[Dict[str, Any]],
    ) -> str:
        """Fingerprint an exact host-native recovery result.

        This deliberately has no content heuristic. The digest is trusted only
        after this engine has emitted the exact snapshot from a successful,
        cancellation-fenced native recovery, and it lives in its own namespace.
        That lets the next ingest distinguish host adoption from rejection
        without treating arbitrary summary-looking user content as replay.
        """
        if not messages:
            return ""
        recent_tools = _hermes_salvage_protected_positions(messages)
        identities = [self._message_replay_identity(message, allow_pruned_tool_alias=i not in recent_tools)
                      for i, message in enumerate(messages)]
        if any(_has_lossy_redacted_identity(identity) for identity in identities):
            # A digest-less placeholder makes different rows hash alike; such a
            # snapshot is never replay proof (#484 round 2).
            return ""
        payload = json.dumps(
            {"version": 1, "messages": [list(identity) for identity in identities]},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _replay_snapshot_prefix_digests(
        self,
        messages: List[Dict[str, Any]],
        *,
        native_recovery: bool = False,
        compacted_active: bool = False,
        session_end: bool = False,
    ) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
        """Index exact legacy digests by cut, resolving each identity once (#1090).

        The version-1 JSON envelope sorts ``messages`` before ``version``. Feed
        its open array and each serialized identity into one SHA-256 state;
        closing a COPY with the constant suffix yields the same bytes/digest
        as the legacy whole-prefix serialization. Hashing prefix bytes again
        would still be quadratic even if identities were cached.

        Eligibility is prefix-local and namespace-specific: native recovery
        refuses every prefix containing a lossy identity; engine proof needs
        both anchors; session-end proof needs the summary anchor only. Empty
        namespaces do no work. This is a call-local view, never a durable cache
        of payload files or a change to persisted proof metadata.
        """
        native: dict[int, str] = {}
        active: dict[int, str] = {}
        ended: dict[int, str] = {}
        if not (native_recovery or compacted_active or session_end):
            return native, active, ended
        state = hashlib.sha256(b'{"messages":[')
        has_lossy_identity = False
        has_lcm_system_note = False
        has_generated_summary = False
        recent_tools = _hermes_salvage_protected_positions(messages)
        for cursor, message in enumerate(messages, 1):
            if compacted_active or session_end:
                role = str(message.get("role") or "")
                content = normalize_content_value(message.get("content")) or ""
                if role == "system":
                    has_lcm_system_note |= (
                        "[Note: This conversation uses Lossless Context Management (LCM)." in content
                        and "Earlier turns have been compacted into hierarchical summaries below." in content
                    )
                elif "[Expand for details:" in content:
                    has_generated_summary |= bool(re.search(
                        r"\[(?:Recent|Session Arc|Durable|Depth-\d+) Summary \(d\d+, node \d+\)\]",
                        content,
                    ))
            identity = self._message_replay_identity(message, allow_pruned_tool_alias=cursor - 1 not in recent_tools)
            if native_recovery:
                has_lossy_identity |= _has_lossy_redacted_identity(identity)
            if cursor > 1:
                state.update(b",")
            state.update(json.dumps(
                list(identity), ensure_ascii=False, separators=(",", ":"), sort_keys=True,
            ).encode("utf-8"))
            eligible_native = native_recovery and not has_lossy_identity
            eligible_active = compacted_active and has_lcm_system_note and has_generated_summary
            eligible_end = session_end and has_generated_summary
            if eligible_native or eligible_active or eligible_end:
                closed = state.copy()
                closed.update(b'],"version":1}')
                digest = closed.hexdigest()
                if eligible_native:
                    native[cursor] = digest
                if eligible_active:
                    active[cursor] = digest
                if eligible_end:
                    ended[cursor] = digest
        return native, active, ended

    def _replay_snapshot_metadata_key(
        self,
        prefix: str,
        session_id: str | None = None,
    ) -> str:
        return f"{prefix}:{session_id if session_id is not None else getattr(self, '_session_id', '')}"

    def _load_replay_snapshot_digests(
        self,
        prefix: str,
        session_id: str | None = None,
    ) -> list[str]:
        """Load a bounded, versioned digest list from a replay-proof namespace.

        Any missing/corrupt/unreadable metadata resolves to an empty list, so a
        caller can never mistake a load failure for durable replay proof.
        """
        effective_session_id = (
            session_id if session_id is not None else getattr(self, "_session_id", "")
        )
        if not effective_session_id:
            return []
        store = getattr(self, "_store", None)
        if store is None:
            return []
        try:
            data = store.read_metadata_json(
                self._replay_snapshot_metadata_key(prefix, effective_session_id)
            )
        except Exception:
            logger.debug("LCM replay snapshot metadata load failed", exc_info=True)
            return []
        if not isinstance(data, dict) or data.get("version") != 1:
            return []
        raw_digests = data.get("digests")
        if not isinstance(raw_digests, list):
            return []
        ordered: list[str] = []
        for digest in raw_digests:
            normalized = str(digest)
            if re.fullmatch(r"[0-9a-f]{64}", normalized) and normalized not in ordered:
                ordered.append(normalized)
        return ordered[-16:]

    def _remember_replay_snapshot(
        self,
        prefix: str,
        digest: str,
    ) -> None:
        if not getattr(self, "_session_id", ""):
            return
        store = getattr(self, "_store", None)
        if store is None or not digest:
            return
        ordered = self._load_replay_snapshot_digests(prefix)
        ordered = [item for item in ordered if item != digest]
        ordered.append(digest)
        ordered = ordered[-16:]
        try:
            self._write_compaction_metadata(
                self._replay_snapshot_metadata_key(prefix),
                json.dumps({"version": 1, "digests": ordered}, sort_keys=True),
                skip_unchanged=True,
            )
        except Exception:
            # Missing metadata must fail toward duplicate preservation, never
            # toward silently dropping an ambiguous incoming delta.
            logger.debug("LCM replay snapshot metadata write failed", exc_info=True)

    # -- Engine-assembled compacted snapshot proof (consumed by normal ingest) --

    def _active_replay_snapshot_metadata_key(self) -> str:
        return self._replay_snapshot_metadata_key(_COMPACTED_ACTIVE_REPLAY_METADATA_PREFIX)

    def _load_compacted_active_replay_snapshot_digests(self) -> list[str]:
        return self._load_replay_snapshot_digests(_COMPACTED_ACTIVE_REPLAY_METADATA_PREFIX)

    def _remember_compacted_active_replay_snapshot(
        self,
        messages: List[Dict[str, Any]],
    ) -> None:
        self._remember_replay_snapshot(
            _COMPACTED_ACTIVE_REPLAY_METADATA_PREFIX,
            self._compacted_active_replay_snapshot_digest(messages),
        )

    def _load_native_recovery_replay_snapshot_digests(
        self,
        session_id: str | None = None,
    ) -> list[str]:
        return self._load_replay_snapshot_digests(
            _NATIVE_RECOVERY_REPLAY_METADATA_PREFIX,
            session_id,
        )

    def _remember_native_recovery_replay_snapshot_digest(
        self,
        digest: str,
    ) -> None:
        self._remember_replay_snapshot(
            _NATIVE_RECOVERY_REPLAY_METADATA_PREFIX,
            digest,
        )

    # -- Session-end full-history proof (consumed ONLY by current-session
    #    full-history session-end ingest) --

    def _load_session_end_replay_snapshot_digests(self) -> list[str]:
        return self._load_replay_snapshot_digests(_SESSION_END_REPLAY_METADATA_PREFIX)

    def _remember_session_end_replay_snapshot(
        self,
        session_id: str,
        messages: List[Dict[str, Any]],
    ) -> None:
        # Bind proof strictly to the currently-bound session. A late/off-current
        # end (e.g. session A ending after B is bound) must never write proof
        # under the bound session's namespace.
        if session_id != getattr(self, "_session_id", ""):
            return
        self._remember_replay_snapshot(
            _SESSION_END_REPLAY_METADATA_PREFIX,
            self._session_end_replay_snapshot_digest(messages),
        )

    @staticmethod
    def _matches_store_tail_suffix(
        stored_tail: list[tuple[str, str, str, str, str]],
        candidate_prefix: list[tuple[str, str, str, str, str]],
        literal_prefix: list[tuple[str, str, str, str, str]] | None = None,
    ) -> bool:
        if not candidate_prefix:
            return True
        if len(candidate_prefix) > len(stored_tail):
            return False
        # #1385: match the durable occurrence's literal identity before its salvage alias.
        # _contains_identity_window skips this rule when no literal differs; a new admissible form must update it too.
        return all(stored == literal or stored == candidate for stored, literal, candidate in zip(
            stored_tail[-len(candidate_prefix):], literal_prefix or candidate_prefix, candidate_prefix))

    @staticmethod
    def _strip_inline_persisted_output_generation_identity(
        identity: tuple[str, str, str, str, str],
    ) -> tuple[str, str, str, str, str]:
        role, content, tool_call_id, tool_calls, tool_name = identity
        if role != "tool" or not isinstance(content, str):
            return identity
        stripped = re.sub(
            r"\n?\[LCM persisted-output file generation: "
            r"size=\d+; mtime_ns=\d+; ctime_ns=\d+\]\n?(?=</persisted-output>)",
            "\n",
            content,
        )
        return (role, stripped, tool_call_id, tool_calls, tool_name)

    def _stored_row_has_durable_persisted_output_marker(self, row: Dict[str, Any]) -> bool:
        if str(row.get("role") or "") != "tool":
            return False
        content = normalize_content_value(row.get("content")) or ""
        ref = extract_externalized_ref(content)
        if not ref:
            return False
        return externalized_tool_result_has_persisted_output_marker(
            ref,
            config=self._config,
            hermes_home=self._hermes_home,
        )

    @staticmethod
    def _persisted_output_durable_wildcard_identity(
        identity: tuple[str, str, str, str, str],
    ) -> tuple[str, str, str, str, str]:
        role, _content, tool_call_id, tool_calls, tool_name = identity
        return (
            role,
            "[LCM persisted-output durable replay]",
            tool_call_id,
            tool_calls,
            tool_name,
        )

    def _matches_persisted_output_durable_full_replay(
        self,
        candidate_messages: list[Dict[str, Any]],
        candidate_prefix: list[tuple[str, str, str, str, str]],
        stored_tail: list[tuple[str, str, str, str, str]],
        stored_tail_rows: list[Dict[str, Any]] | None,
    ) -> bool:
        if not stored_tail_rows or len(candidate_prefix) != len(stored_tail) or len(candidate_messages) != len(candidate_prefix):
            return False
        transformed_candidate: list[tuple[str, str, str, str, str]] = []
        transformed_stored: list[tuple[str, str, str, str, str]] = []
        saw_persisted_output = False
        for candidate_msg, candidate_identity, stored_identity, stored_row in zip(
            candidate_messages,
            candidate_prefix,
            stored_tail,
            stored_tail_rows,
        ):
            candidate_content = normalize_content_value(candidate_msg.get("content")) or ""
            candidate_is_persisted_marker = (
                str(candidate_msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(candidate_content)
            )
            stored_is_persisted_output = self._stored_row_has_durable_persisted_output_marker(stored_row)
            if candidate_is_persisted_marker or stored_is_persisted_output:
                if (
                    not candidate_is_persisted_marker
                    or not stored_is_persisted_output
                    or not self._has_durable_persisted_output_replay_identity(candidate_msg)
                ):
                    return False
                saw_persisted_output = True
                transformed_candidate.append(self._persisted_output_durable_wildcard_identity(candidate_identity))
                transformed_stored.append(self._persisted_output_durable_wildcard_identity(stored_identity))
                continue
            transformed_candidate.append(candidate_identity)
            transformed_stored.append(stored_identity)
        return saw_persisted_output and transformed_candidate == transformed_stored

    @classmethod
    def _identity_content_for_active_cleanup(cls, content: str) -> Any:
        """Decode canonical stored JSON content before active-cleanup checks.

        Structured assistant content is persisted as deterministic JSON. Active
        replay cleanup sees the original list/dict shape, so restart
        reconciliation has to decode the stored identity before deciding whether
        a durable assistant row could be absent from sanitized active context.
        """
        if not isinstance(content, str):
            return content
        try:
            decoded = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            return content
        if isinstance(decoded, (list, dict)) and normalize_content_value(decoded) == content:
            return decoded
        return content

    @classmethod
    def _active_cleanup_replay_identity(
        cls,
        identity: tuple[str, str, str, str, str],
    ) -> tuple[str, str, str, str, str] | None:
        role, content, tool_call_id, tool_calls, tool_name = identity
        if role != "assistant":
            return identity
        msg: dict[str, Any] = {
            "role": role,
            "content": cls._identity_content_for_active_cleanup(content),
        }
        if tool_calls:
            try:
                decoded_tool_calls = json.loads(tool_calls)
            except (TypeError, ValueError, json.JSONDecodeError):
                decoded_tool_calls = tool_calls
            msg["tool_calls"] = decoded_tool_calls
        cleaned = _clean_active_assistant_message(msg)
        if cleaned is None:
            return None
        return (
            role,
            normalize_content_value(cleaned.get("content")) or "",
            tool_call_id,
            tool_calls,
            tool_name,
        )

    @staticmethod
    def _is_quarantined_assistant_replay_identity(identity: tuple[str, str, str, str, str]) -> bool:
        role, content, _tool_call_id, _tool_calls, _tool_name = identity
        if role != "assistant":
            return False
        text = str(content or "").strip()
        return bool(
            re.fullmatch(
                r"\[Externalized LCM ingest payload: assistant output quarantined; "
                r"kind=quarantined_assistant_output; "
                r"reason=[A-Za-z0-9_.:/-]+; "
                r"field=[A-Za-z0-9_.:/<>\[\]-]+; "
                r"chars=\d+; bytes=\d+; "
                r"ref=[^\]\s]+\]",
                text,
            )
            or re.fullmatch(
                r"\[LCM active replay placeholder: assistant output quarantined; "
                r"kind=quarantined_assistant_output; "
                r"reason=[A-Za-z0-9_.:/-]+; "
                r"scope=ignored_message_pattern; field=content; "
                r"chars=\d+; bytes=\d+; "
                r"sha256=[0-9a-f]{16}\]",
                text,
            )
        )

    def _stored_tail_for_sanitized_active_replay(
        self,
        stored_tail: list[tuple[str, str, str, str, str]],
    ) -> list[tuple[str, str, str, str, str]]:
        """Mirror active-context cleanup for restart replay reconciliation.

        Raw storage remains lossless. This view is used only to reconcile a
        restarted process when the host replays sanitized active context where
        assistant rows may be removed or have internal content stripped.
        """
        sanitized_tail: list[tuple[str, str, str, str, str]] = []
        for identity in stored_tail:
            cleaned_identity = self._active_cleanup_replay_identity(identity)
            if cleaned_identity is not None:
                sanitized_tail.append(cleaned_identity)
        return sanitized_tail

    def _prepare_tail_replay_run(self, run: _TailReplayRun) -> None:
        messages = run.messages
        stored_tail = run.stored_tail
        stored_tail_rows = run.stored_tail_rows
        allow_session_end_replay_proof = run.allow_session_end_replay_proof

        # One projection over the complete list (#488), by position: one object per position (F6).
        seen: set = set()
        messages = [dict(m) if id(m) in seen or seen.add(id(m)) else m for m in messages]
        active_lineage_identities = self._active_folded_tail_identity_overrides(
            messages
        )
        occurrences, v4 = self._replay_occurrences(messages)
        occurrence_by_id = {id(m): occurrence for m, occurrence in zip(messages, occurrences)}
        occurrence_identities = {  # a #499 composite is new content, stored whole: never its remainder (F2)
            id(m): self._message_replay_identity(m, stored_row=True) if _merged_composite(e) else i
            for m, (e, i) in zip(messages, occurrences) if i is not None
        }
        scaffold_ids = {id(m) for m, (_e, i) in zip(messages, occurrences) if i is None}
        objective_ids = {
            id(m) for m, (e, _i) in zip(messages, occurrences) if e.kind == "objective" and e.generated_span is not None
        }

        def active_identity(
            message: Dict[str, Any],
        ) -> tuple[str, str, str, str, str]:
            return occurrence_identities.get(id(message)) or self._message_replay_identity(message, strip_carrier=False)

        pruned_source_ids = {  # #773: host rows that took a stored row's identity (see the tool anchors)
            id(m) for m in messages
            if m.get("role") == "tool"
            and normalize_content_value(m.get("content")) == _HERMES_PRUNED_TOOL_PLACEHOLDER
            and active_identity(m)[1] != _HERMES_PRUNED_TOOL_PLACEHOLDER
        }

        sanitized_replay_tail = self._stored_tail_for_sanitized_active_replay(stored_tail)
        effective_session_count = len(sanitized_replay_tail)
        sanitized_tail_collapsed = len(sanitized_replay_tail) < len(stored_tail)
        boundary_messages = list(stored_tail_rows or [])
        if not boundary_messages:
            for role, content, tool_call_id, tool_calls, tool_name in stored_tail:
                try:
                    decoded_tool_calls = json.loads(tool_calls) if tool_calls else []
                except (TypeError, ValueError, json.JSONDecodeError):
                    decoded_tool_calls = []
                boundary_messages.append({
                    "role": role,
                    "content": content,
                    "tool_call_id": tool_call_id,
                    "tool_calls": decoded_tool_calls,
                    "tool_name": tool_name,
                })
        effective_fresh_tail_count = self._fresh_tail_boundary(boundary_messages).count
        # Engine-assembled compacted-snapshot proof is always eligible. The
        # session-end full-history proof namespace is admitted ONLY for the
        # current-session full-history session-end ingest; ordinary
        # ingest/compress/tool-call reconciliation must never consume it, so a
        # host-supplied session-end history cannot silently skip a fresh delta.
        engine_snapshot_digests = set(self._load_compacted_active_replay_snapshot_digests())
        native_recovery_snapshot_digests = set(
            self._load_native_recovery_replay_snapshot_digests()
        )
        session_end_snapshot_digests = (
            set(self._load_session_end_replay_snapshot_digests())
            if allow_session_end_replay_proof
            else set()
        )
        # Durable tool-result identities: WHOLE replay identities
        # ``(role, normalized content, tool_call_id, tool_calls)`` for the tool
        # rows that carry an execution id -- not a set of bare ids.
        #
        # Keeping the whole tuple is load-bearing, and the reason is the
        # opposite of an id-uniqueness assumption. LCM does NOT get to assume a
        # host mints each ``tool_call_id`` once: no enforced contract makes them
        # unique per session, and this codebase already says so in the one place
        # that resolves content by id --
        # ``find_externalized_tool_result_content_for_call`` documents that "a
        # reused tool-call id alone is not sufficient proof" and demands
        # marker-specific metadata alongside it.
        #
        # So the tool-anchored terms below are a proof for a narrower reason: a
        # candidate row only matches when its ENTIRE identity, content included,
        # equals a durable row's. If a provider or gateway re-issues an id for a
        # genuinely new invocation, that call's result differs, no durable
        # identity matches, and the batch falls through to the ambiguous-delta
        # path and persists (#259: visible duplication beats silent loss).
        # Pinned by
        # ``test_reused_tool_call_id_with_new_result_content_is_persisted_not_replayed``.
        #
        # Residual, accepted deliberately: an id reused for a BYTE-IDENTICAL
        # repeat is indistinguishable from replay here and is skipped, so a
        # repeated identical call collapses to one durable pair. What is dropped
        # is byte-identical to a row the store already holds, and the advance is
        # recorded on ``_last_ingest_reconciliation`` rather than being silent.
        # Narrowing this match to the id alone would turn that bounded
        # de-duplication into real data loss.
        #
        # Lossy-redacted rows are excluded, because for them that residual is
        # NOT bounded. A ``password_assignment`` placeholder deliberately omits
        # the sha256 digest, so it carries only ``chars``/``bytes``; redaction
        # runs on the ingest path before reconciliation, so two genuinely
        # different secrets of the same length arrive here as the SAME identity.
        # Content equality then stops being evidence of anything and the "byte
        # identical" premise above no longer holds. Such a row must fall through
        # to the ambiguous-delta path (#259) instead of being proven replay.
        # The exclusion is identity-wide (``_has_lossy_redacted_identity``), not
        # content-only: redaction rewrites ``tool_calls`` too.
        stored_tool_identities = {
            identity
            for identity in stored_tail
            if identity[0] == "tool"
            and identity[2]
            and not _has_lossy_redacted_identity(identity)
        }
        # Every identity the tool-anchored terms are allowed to advance over
        # must itself be durable, on either the raw or the cleaned-up view.
        durable_replay_identities = set(stored_tail) | set(sanitized_replay_tail)
        native_prefix_digests, engine_prefix_digests, session_end_prefix_digests = (
            self._replay_snapshot_prefix_digests(
                messages,
                native_recovery=bool(native_recovery_snapshot_digests),
                compacted_active=bool(engine_snapshot_digests),
                session_end=bool(session_end_snapshot_digests),
            )
        )

        run.messages = messages
        run.active_lineage_identities = active_lineage_identities
        run.occurrence_by_id = occurrence_by_id
        run.v4 = v4
        run.scaffold_ids = scaffold_ids
        run.scaffold_positions = [index for index, msg in enumerate(messages) if id(msg) in scaffold_ids]
        run.objective_ids = objective_ids
        run.active_identity = active_identity
        run.pruned_source_ids = pruned_source_ids
        run.sanitized_replay_tail = sanitized_replay_tail
        run.effective_session_count = effective_session_count
        run.sanitized_tail_collapsed = sanitized_tail_collapsed
        run.effective_fresh_tail_count = effective_fresh_tail_count
        run.engine_snapshot_digests = engine_snapshot_digests
        run.native_recovery_snapshot_digests = native_recovery_snapshot_digests
        run.session_end_snapshot_digests = session_end_snapshot_digests
        run.stored_tool_identities = stored_tool_identities
        run.durable_replay_identities = durable_replay_identities
        run.native_prefix_digests = native_prefix_digests
        run.engine_prefix_digests = engine_prefix_digests
        run.session_end_prefix_digests = session_end_prefix_digests


    def _build_walk_projection(self, run: _TailReplayRun) -> _WalkProjection | bool:
        """Whole-list projection facts, or False when a row's projection can read live state (#2924 2b)."""
        if self._compiled_ignore_message_patterns:
            return False
        limit = sys.get_int_max_str_digits()
        facts = _WalkProjection(limit, [], [], [], [], [], [], [], [], len(run.messages), [], [], 0, [], [])
        for index, msg in enumerate(run.messages):
            if id(msg) in run.scaffold_ids:
                continue
            if type(msg) is not dict:
                return False
            fields = tuple(map(msg.get, _REPLAY_IDENTITY_FIELDS))
            role, content = fields[0], fields[1]
            if type(role) is not str or not (content is None or type(content) in (str, list)):
                return False
            try:
                facts.snapshot.append((msg, _walk_snapshot_fields(msg)))
            except Exception:  # a list that cannot be encoded (or changed while read): the loop runs
                return False
            text = text_content_for_pattern_matching(content) or ""
            if _IGNORED_REPLAY_PLACEHOLDER_RE.fullmatch(text.strip()):
                return False  # the ignored-placeholder check reads the live ledger per candidate
            identity = run.active_identity(msg)
            if id(msg) in run.pruned_source_ids:
                calls, *labels = fields[2], *fields[3:]
                if (role != "tool" or content != _HERMES_PRUNED_TOOL_PLACEHOLDER
                        or (calls is not None and not (type(calls) is list and not calls))
                        or any(label is not None and type(label) is not str for label in labels)):
                    # Outside _literal_pruned_replay_identity's memo rule its literal identity is computed live
                    # (with calls it can read the store's survival projection), so the loop runs.
                    return False
                literal = self._literal_pruned_replay_identity(run, msg)
            else:
                literal = identity
            if facts.first_quarantined == len(run.messages) and self._is_quarantined_assistant_replay_identity(identity):
                facts.first_quarantined = index
            facts.vis_pos.append(index)
            facts.vis_msgs.append(msg)
            facts.vis_ids.append(identity)
            facts.lit_vis.append(literal)
            if self._is_volatile_ignored_quarantine_placeholder({"role": role}, text):
                continue
            position = len(facts.np_pos)
            facts.np_pos.append(index)
            facts.np_msgs.append(msg)
            facts.np_ids.append(identity)
            facts.lit_np.append(literal)
            if marker := run.persisted_marker_text(msg):
                facts.np_marker_idx.append(position)
                facts.np_marker_text.append(marker)
            if facts.np_first_lossy == position and not _has_lossy_redacted_identity(identity):
                facts.np_first_lossy = position + 1
            if identity[0] == "tool" and identity[2] and id(msg) not in run.pruned_source_ids:
                facts.np_anchor_idx.append(position)
            if identity[0] == "user":
                facts.np_user_idx.append(position)
        if sys.get_int_max_str_digits() != limit:
            return False
        return facts

    def _project_replay_candidate(
        self, run: _TailReplayRun, candidate: _TailReplayCandidate,
    ) -> None:
        facts = run.walk_projection
        if facts is None:
            facts = run.walk_projection = self._build_walk_projection(run)
            if facts:
                run.walk_facts = facts
        if facts and facts.digit_limit != sys.get_int_max_str_digits():
            # The candidates so far read the facts; they stand only if no row had changed by now.
            run.walk_facts_stale = run.walk_facts_stale or not facts.rows_same()
            facts = run.walk_projection = False
        if facts:
            # #2924 2b: the same lists 2959's loop builds, read from whole-list facts.
            vc, nc = facts.counts(candidate.cursor)
            visible, visible_prefix, _literal_visible, identity_messages, prefix, _literal = facts.lists(vc, nc)
            first_quarantined = min(facts.first_quarantined, candidate.cursor)
            has_quarantined = first_quarantined < candidate.cursor
            for index in run.scaffold_positions:
                if index >= first_quarantined:
                    break
                if self._is_quarantined_assistant_replay_identity(run.active_identity(run.messages[index])):
                    has_quarantined = True
                    break
            candidate.walk_counts = (vc, nc)
            candidate.candidate_visible_messages = visible
            candidate.filtered_candidate_placeholders = nc < vc
            candidate.candidate_has_scaffold_evidence = (
                bool(run.scaffold_positions) and run.scaffold_positions[0] < candidate.cursor
            )
            candidate.candidate_has_quarantined_replay_evidence = has_quarantined
            candidate.candidate_identity_messages = identity_messages
            candidate.candidate_visible_prefix = visible_prefix
            candidate.candidate_prefix = prefix
            return
        visible = run.projection_visible
        identity_messages = run.projection_identity_messages
        visible_prefix = run.projection_visible_prefix
        prefix = run.projection_prefix
        visible_count = identity_count = 0
        first_quarantined = candidate.cursor
        limit = sys.get_int_max_str_digits()
        for index, msg in enumerate(candidate.candidate_messages):
            row_id = id(msg)
            if row_id in run.scaffold_ids:
                continue
            role, content = msg.get("role"), msg.get("content")
            row = run.projection_rows.get(row_id)
            if (
                row is None
                or (role is not row.role and (type(role) is not str or role != row.role))
                or (content is not row.content and (type(content) is not str or content != row.content))
                or row.digit_limit != limit
            ):
                text = text_content_for_pattern_matching(content) or ""
                cacheable = type(msg) is dict and type(role) is str and type(content) is str
                # Every non-scaffold row has a prepared occurrence identity. The
                # fallback on scaffold rows can read externalized data and stays live.
                identity = run.active_identity(msg)
                row = _ReplayProjectionRow(
                    role, content, limit, text,
                    # Use the same role sample as the key when publishing a memo entry.
                    self._is_volatile_ignored_quarantine_placeholder({"role": role} if cacheable else msg, text),
                    bool(_IGNORED_REPLAY_PLACEHOLDER_RE.fullmatch(text.strip())),
                    identity, self._is_quarantined_assistant_replay_identity(identity),
                )
                if cacheable:
                    run.projection_rows[row_id] = row
            if row.quarantined_identity and first_quarantined == candidate.cursor:
                first_quarantined = index

            # The empty text/pattern cases are deterministic. Configured regexes
            # can time out, so those searches still run against the live patterns.
            if (row.text and self._compiled_ignore_message_patterns
                    and self._matches_ignore_message_patterns(msg)):
                continue
            if visible_count == len(visible):
                visible.append(msg)
                visible_prefix.append(row.identity)
            elif visible[visible_count] is not msg or visible_prefix[visible_count] is not row.identity:
                visible[visible_count] = msg
                visible_prefix[visible_count] = row.identity
            visible_count += 1

            if (
                row.volatile_placeholder
                or (row.possible_ignored_placeholder
                    and self._is_ignored_active_replay_placeholder(msg, row.text))
                or (
                    self._compiled_ignore_message_patterns
                    and self._is_quarantined_assistant_replay_identity(run.active_identity(msg))
                    and self._matches_ignore_message_patterns(msg, stored_row=True)
                )
            ):
                continue
            if identity_count == len(identity_messages):
                identity_messages.append(msg)
                prefix.append(row.identity)
            elif identity_messages[identity_count] is not msg or prefix[identity_count] is not row.identity:
                identity_messages[identity_count] = msg
                prefix[identity_count] = row.identity
            identity_count += 1

        # All consumers finish within this cursor iteration. Rewrite only slots
        # whose membership moved, then discard the unused suffix in place.
        del visible[visible_count:]
        del visible_prefix[visible_count:]
        del identity_messages[identity_count:]
        del prefix[identity_count:]

        has_quarantined = first_quarantined < candidate.cursor
        for index in run.scaffold_positions:
            if index >= first_quarantined:
                break
            if self._is_quarantined_assistant_replay_identity(run.active_identity(run.messages[index])):
                has_quarantined = True
                break

        candidate.candidate_visible_messages = visible
        candidate.filtered_candidate_placeholders = identity_count < visible_count
        candidate.candidate_has_scaffold_evidence = (
            bool(run.scaffold_positions) and run.scaffold_positions[0] < candidate.cursor
        )
        candidate.candidate_has_quarantined_replay_evidence = has_quarantined
        candidate.candidate_identity_messages = identity_messages
        candidate.candidate_visible_prefix = visible_prefix
        candidate.candidate_prefix = prefix

    def _collect_replay_anchors(
        self, run: _TailReplayRun, candidate: _TailReplayCandidate,
    ) -> None:
        sanitized_replay_tail = run.sanitized_replay_tail
        stored_tail = run.stored_tail
        engine_prefix_digests = run.engine_prefix_digests
        session_end_prefix_digests = run.session_end_prefix_digests
        engine_snapshot_digests = run.engine_snapshot_digests
        active_lineage_identities = run.active_lineage_identities
        occurrence_by_id = run.occurrence_by_id
        v4 = run.v4
        session_end_snapshot_digests = run.session_end_snapshot_digests
        pruned_source_ids = run.pruned_source_ids
        stored_tool_identities = run.stored_tool_identities
        durable_replay_identities = run.durable_replay_identities
        candidate_prefix = candidate.candidate_prefix
        literal_prefix = candidate.literal_prefix
        cursor = candidate.cursor
        candidate_identity_messages = candidate.candidate_identity_messages

        matches_sanitized_tail = (
            len(candidate_prefix) <= len(sanitized_replay_tail)
            and self._matches_store_tail_suffix(sanitized_replay_tail, candidate_prefix, literal_prefix)
        )
        matches_raw_tail = self._matches_store_tail_suffix(stored_tail, candidate_prefix, literal_prefix)
        engine_snapshot_digest = engine_prefix_digests.get(cursor, "")
        session_end_snapshot_digest = session_end_prefix_digests.get(cursor, "")
        has_registered_engine_snapshot = (
            bool(engine_snapshot_digest)
            and engine_snapshot_digest in engine_snapshot_digests
        )
        has_ordered_folded_snapshot_mapping = False
        if has_registered_engine_snapshot and active_lineage_identities:
            candidate_store_ids = self._get_store_id_map_for_messages(
                candidate_identity_messages,
                [occurrence_by_id[id(m)] for m in candidate_identity_messages] if v4 else None,
                uid_first=False,
            )
            ordered_store_ids = [
                int(candidate_store_ids.get(id(message)) or 0)
                for message in candidate_identity_messages
            ]
            has_ordered_folded_snapshot_mapping = (
                bool(ordered_store_ids)
                and all(store_id > 0 for store_id in ordered_store_ids)
                and ordered_store_ids == sorted(set(ordered_store_ids))
            )
        has_durable_compacted_snapshot_replay = (
            (
                has_registered_engine_snapshot
            )
            or (
                bool(session_end_snapshot_digest)
                and session_end_snapshot_digest in session_end_snapshot_digests
            )
        ) and (
            matches_sanitized_tail
            or matches_raw_tail
            or has_ordered_folded_snapshot_mapping
        )
        # Tool-anchored replay evidence. Unlike the snapshot-digest proof
        # above -- which is a registered engine-assembled fingerprint -- this
        # term is anchored on a durable tool row carrying an execution id.
        # The anchor is NOT "the id is minted once": LCM does not get to
        # assume that (see ``stored_tool_identities``). What it requires is
        # that every disjunct below exact-match the WHOLE identity -- role,
        # normalized content, tool_call_id and tool_calls -- against durable
        # rows; content resemblance alone never qualifies.
        # #773: a host-pruned tool row that took its stored row's identity matches that row by
        # construction, not by content, so it is never an anchor: a genuinely new call that reuses
        # an id and whose result is literally the placeholder text is persisted, not advanced over.
        facts = run.walk_projection if candidate.walk_counts is not None else None
        candidate_tool_anchor_indexes = [
            index
            for index, (msg, identity) in enumerate(zip(candidate_identity_messages, candidate_prefix))
            if identity[0] == "tool" and identity[2] and id(msg) not in pruned_source_ids
        ] if facts is None else facts.anchor_indexes(candidate.walk_counts[1])
        candidate_has_tool_anchor = bool(candidate_tool_anchor_indexes)
        # ...and that exact-identity match is only evidence when EVERY
        # identity the terms below advance over is lossless. A lossy
        # sensitive redaction collapses distinct secrets of equal length
        # onto one placeholder, so a collapsed component proves nothing and
        # the anchor cannot carry the length-guard bypass below.
        #
        # The scope is the whole prefix, and both redacted components of
        # each identity, because the terms below match the whole prefix:
        # ``login(password=abcdef)`` and ``login(password=ghijkl)`` differ
        # only inside the issuing assistant's ``tool_calls`` and can return
        # the same innocuous result, so a fence reading only the tool row's
        # content sees nothing lossy and lets ``candidate_ends_with_``
        # ``replayed_tool_result`` advance over the second real call.
        candidate_has_lossy_redacted_replay_identity = any(
            _has_lossy_redacted_identity(identity) for identity in candidate_prefix
        ) if facts is None else facts.np_first_lossy < candidate.walk_counts[1]
        candidate_tool_identities = {
            candidate_prefix[index] for index in candidate_tool_anchor_indexes
        }
        # The tool pair itself is durable, the prefix ends on that durable
        # tool result, and everything ahead of it is the contentless
        # assistant that issued the call -- required to be durable too, so
        # this term can never advance over a row the store has not seen.
        # Whatever follows the pair in the incoming batch is left to the
        # caller as a genuinely new delta.
        candidate_ends_with_replayed_tool_result = (
            len(candidate_tool_anchor_indexes) == 1
            and candidate_tool_anchor_indexes[0] == len(candidate_prefix) - 1
            and candidate_tool_identities.issubset(stored_tool_identities)
            and all(
                identity[0] == "assistant"
                and not identity[1]
                and identity in durable_replay_identities
                for identity in candidate_prefix[: candidate_tool_anchor_indexes[0]]
            )
        )
        # A restart can replay a durable window from the MIDDLE of the
        # session, so suffix matching alone misses it. Accept a contiguous
        # exact window anywhere in the durable tail, but never one that
        # spans a user turn after the last tool anchor: a user turn is the
        # boundary at which a repeated window stops being provably replay
        # and becomes an ambiguous delta, which main persists by design
        # (#259 -- visible duplication is preferred over silent loss).
        candidate_has_user_after_tool_anchor = candidate_has_tool_anchor and (any(
            identity[0] == "user"
            for identity in candidate_prefix[candidate_tool_anchor_indexes[-1] + 1 :]
        ) if facts is None else facts.has_user_between(candidate_tool_anchor_indexes[-1], candidate.walk_counts[1]))
        matches_tool_anchored_stale_window = (
            candidate_has_tool_anchor
            and not candidate_has_user_after_tool_anchor
            and any(
                # #2924: only starts aligned on the last tool anchor can match; same answer as a full scan.
                _contains_anchored_identity_window(
                    tail, candidate_prefix, literal_prefix,
                    candidate_tool_anchor_indexes[-1], run.tail_window_positions(tail),
                )
                for tail in (sanitized_replay_tail, stored_tail)
            )
        )

        candidate.matches_sanitized_tail = matches_sanitized_tail
        candidate.matches_raw_tail = matches_raw_tail
        candidate.has_durable_compacted_snapshot_replay = has_durable_compacted_snapshot_replay
        candidate.candidate_has_tool_anchor = candidate_has_tool_anchor
        candidate.candidate_has_lossy_redacted_replay_identity = candidate_has_lossy_redacted_replay_identity
        candidate.candidate_ends_with_replayed_tool_result = candidate_ends_with_replayed_tool_result
        candidate.matches_tool_anchored_stale_window = matches_tool_anchored_stale_window

    def _collect_persisted_replay_evidence(
        self, run: _TailReplayRun, candidate: _TailReplayCandidate,
    ) -> None:
        """Record persisted-output replay matches and recovery gaps for this candidate."""
        stored_tail = run.stored_tail
        stored_tail_rows = run.stored_tail_rows
        sanitized_replay_tail = run.sanitized_replay_tail
        candidate_identity_messages = candidate.candidate_identity_messages
        candidate_prefix = candidate.candidate_prefix
        matches_raw_tail = candidate.matches_raw_tail

        facts = run.walk_projection if candidate.walk_counts is not None else None
        candidate_has_persisted_marker = (any(map(run.persisted_marker_text, candidate_identity_messages))
                                          if facts is None else facts.has_marker(candidate.walk_counts[1]))
        matches_durable_persisted_output_full_replay = self._matches_persisted_output_durable_full_replay(
            candidate_identity_messages,
            candidate_prefix,
            stored_tail,
            stored_tail_rows,
        )
        candidate_has_unrecoverable_persisted_marker = any(
            (text := run.persisted_marker_text(msg))
            and recover_hermes_persisted_output_with_file_stat(
                text,
                hermes_home=self._hermes_home,
            )
            is None
            for msg in candidate_identity_messages
        ) if facts is None else any(
            recover_hermes_persisted_output_with_file_stat(text, hermes_home=self._hermes_home) is None
            for text in facts.marker_texts(candidate.walk_counts[1])
        )
        matches_inline_generation_cleanup_tail = False
        if candidate_has_unrecoverable_persisted_marker:
            def generationless_identity(identity):
                """Strip generation metadata once per identity in this replay run."""
                cached = run.generationless_identities.get(identity)
                if cached is None:
                    cached = self._strip_inline_persisted_output_generation_identity(identity)
                    run.generationless_identities[identity] = cached
                return cached

            if run.generationless_sanitized_tail is None:
                run.generationless_sanitized_tail = [
                    generationless_identity(identity) for identity in sanitized_replay_tail
                ]
            generationless_sanitized_tail = run.generationless_sanitized_tail
            generationless_candidate_prefix = [
                generationless_identity(identity) for identity in candidate_prefix
            ]
            matches_inline_generation_cleanup_tail = self._matches_store_tail_suffix(
                generationless_sanitized_tail,
                generationless_candidate_prefix,
            )
        raw_tail_suffix = stored_tail[-len(candidate_prefix) :] if matches_raw_tail else []
        raw_suffix_needs_cleanup_equivalence = False
        for identity in raw_tail_suffix:
            limit = sys.get_int_max_str_digits()  # cleanup decodes identity JSON
            key = (identity, limit)
            if key in run.cleanup_identities:
                cleaned = run.cleanup_identities[key]
            else:
                cleaned = self._active_cleanup_replay_identity(identity)
                if sys.get_int_max_str_digits() == limit:
                    run.cleanup_identities[key] = cleaned
            if cleaned != identity:
                raw_suffix_needs_cleanup_equivalence = True
                break

        candidate.candidate_has_persisted_marker = candidate_has_persisted_marker
        candidate.matches_durable_persisted_output_full_replay = matches_durable_persisted_output_full_replay
        candidate.candidate_has_unrecoverable_persisted_marker = candidate_has_unrecoverable_persisted_marker
        candidate.matches_inline_generation_cleanup_tail = matches_inline_generation_cleanup_tail
        candidate.raw_suffix_needs_cleanup_equivalence = raw_suffix_needs_cleanup_equivalence

    def _collect_singleton_replay_evidence(
        self, run: _TailReplayRun, candidate: _TailReplayCandidate,
    ) -> None:
        stored_tail = run.stored_tail
        raw_session_count = run.raw_session_count
        active_identity = run.active_identity
        sanitized_replay_tail = run.sanitized_replay_tail
        effective_session_count = run.effective_session_count
        candidate_messages = candidate.candidate_messages
        candidate_identity_messages = candidate.candidate_identity_messages
        candidate_prefix = candidate.candidate_prefix
        matches_sanitized_tail = candidate.matches_sanitized_tail
        matches_raw_tail = candidate.matches_raw_tail
        candidate_has_unrecoverable_persisted_marker = candidate.candidate_has_unrecoverable_persisted_marker
        matches_inline_generation_cleanup_tail = candidate.matches_inline_generation_cleanup_tail

        # Matching a stored suffix is not enough evidence by itself.  A
        # gateway restart may provide only newly arrived delta messages; if
        # the first delta happens to repeat the durable tail, treating that
        # row as replay silently loses it.  Only advance the cursor when the
        # incoming prefix proves replay by covering the full durable session.
        # A system prompt is a strong anchor. Older/minimal transcripts can
        # start directly with user/assistant turns, so multi-row full replay
        # is accepted only when active cleanup did not collapse the durable
        # tail; otherwise a fresh delta can repeat the remaining visible
        # suffix and must be preserved.
        candidate_has_system = any(identity[0] == "system" for identity in candidate_prefix)
        candidate_dropped_quarantine_replay_placeholder = any(
            self._is_volatile_ignored_quarantine_placeholder(
                msg,
                text_content_for_pattern_matching(msg.get("content")) or "",
            )
            or self._is_ignored_active_replay_placeholder(
                msg,
                text_content_for_pattern_matching(msg.get("content")) or "",
            )
            or (
                self._compiled_ignore_message_patterns
                and self._is_quarantined_assistant_replay_identity(
                    active_identity(msg)
                )
                and self._matches_ignore_message_patterns(msg, stored_row=True)
            )
            for msg in candidate_messages
        )
        has_quarantined_singleton_replay = (
            matches_sanitized_tail
            and len(candidate_prefix) == 1
            and effective_session_count == 1
            and self._is_quarantined_assistant_replay_identity(candidate_prefix[0])
            and self._is_quarantined_assistant_replay_identity(sanitized_replay_tail[0])
        )
        candidate_singleton_original_content = (
            normalize_content_value(candidate_identity_messages[0].get("content")) or ""
            if len(candidate_identity_messages) == 1
            else ""
        )
        has_externalized_singleton_replay = (
            matches_raw_tail
            and len(candidate_prefix) == 1
            and raw_session_count == 1
            and bool(extract_externalized_ref(candidate_singleton_original_content))
            and candidate_prefix == stored_tail
        )
        has_persisted_marker_singleton_replay = (
            matches_raw_tail
            and not candidate_has_unrecoverable_persisted_marker
            and len(candidate_prefix) == 1
            and raw_session_count == 1
            and candidate_prefix == stored_tail
            and candidate_prefix[0][0] == "tool"
            and _is_hermes_persisted_output_marker(candidate_singleton_original_content)
        )
        has_durable_persisted_marker_suffix_replay = (
            (matches_sanitized_tail or matches_raw_tail)
            and any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                and self._has_durable_persisted_output_replay_identity(msg)
                for msg in candidate_messages
            )
        )
        has_filtered_full_replay = (
            matches_sanitized_tail
            and candidate_dropped_quarantine_replay_placeholder
            and len(candidate_prefix) >= effective_session_count
            and effective_session_count > 0
        )
        has_inline_generation_cleanup_replay = (
            matches_inline_generation_cleanup_tail
            and candidate_has_unrecoverable_persisted_marker
            and len(candidate_prefix) >= effective_session_count
            and effective_session_count > 0
        )
        has_inline_persisted_generation_suffix_replay = (
            matches_sanitized_tail
            and any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                and _has_inline_persisted_output_generation_metadata(normalize_content_value(msg.get("content")) or "")
                for msg in candidate_identity_messages
            )
        )

        candidate.candidate_has_system = candidate_has_system
        candidate.has_quarantined_singleton_replay = has_quarantined_singleton_replay
        candidate.has_externalized_singleton_replay = has_externalized_singleton_replay
        candidate.has_persisted_marker_singleton_replay = has_persisted_marker_singleton_replay
        candidate.has_durable_persisted_marker_suffix_replay = has_durable_persisted_marker_suffix_replay
        candidate.has_filtered_full_replay = has_filtered_full_replay
        candidate.has_inline_generation_cleanup_replay = has_inline_generation_cleanup_replay
        candidate.has_inline_persisted_generation_suffix_replay = has_inline_persisted_generation_suffix_replay

    def _complete_replay_evidence(
        self, run: _TailReplayRun, candidate: _TailReplayCandidate,
    ) -> None:
        messages = run.messages
        stored_tail = run.stored_tail
        raw_session_count = run.raw_session_count
        scaffold_ids = run.scaffold_ids
        objective_ids = run.objective_ids
        effective_session_count = run.effective_session_count
        sanitized_tail_collapsed = run.sanitized_tail_collapsed
        effective_fresh_tail_count = run.effective_fresh_tail_count
        cursor = candidate.cursor
        candidate_messages = candidate.candidate_messages
        candidate_prefix = candidate.candidate_prefix
        matches_sanitized_tail = candidate.matches_sanitized_tail
        matches_raw_tail = candidate.matches_raw_tail
        candidate_has_persisted_marker = candidate.candidate_has_persisted_marker
        candidate_has_unrecoverable_persisted_marker = candidate.candidate_has_unrecoverable_persisted_marker
        candidate_has_tool_anchor = candidate.candidate_has_tool_anchor
        candidate_has_lossy_redacted_replay_identity = candidate.candidate_has_lossy_redacted_replay_identity
        matches_tool_anchored_stale_window = candidate.matches_tool_anchored_stale_window
        candidate_ends_with_replayed_tool_result = candidate.candidate_ends_with_replayed_tool_result
        has_durable_persisted_marker_suffix_replay = candidate.has_durable_persisted_marker_suffix_replay
        matches_durable_persisted_output_full_replay = candidate.matches_durable_persisted_output_full_replay
        has_inline_generation_cleanup_replay = candidate.has_inline_generation_cleanup_replay
        has_inline_persisted_generation_suffix_replay = candidate.has_inline_persisted_generation_suffix_replay
        has_persisted_marker_singleton_replay = candidate.has_persisted_marker_singleton_replay
        candidate_has_system = candidate.candidate_has_system
        has_quarantined_singleton_replay = candidate.has_quarantined_singleton_replay
        has_filtered_full_replay = candidate.has_filtered_full_replay
        raw_suffix_needs_cleanup_equivalence = candidate.raw_suffix_needs_cleanup_equivalence

        has_raw_persisted_marker_exact_replay = (
            candidate_has_persisted_marker
            and not candidate_has_unrecoverable_persisted_marker
            and matches_raw_tail
            and candidate_prefix == stored_tail[-len(candidate_prefix) :]
        )
        # Tool-anchored replay proof.
        #
        # The full-replay terms above carry a length guard (a candidate must
        # cover the durable session) because repeated CONTENT ALONE is not
        # proof: a fresh delta can legitimately repeat the visible tail, and
        # treating it as replay silently loses it. The tool-anchored terms
        # drop that length guard, so they need their own justification.
        #
        # It is NOT "a tool_call_id is minted once and cannot be re-issued".
        # LCM cannot assume that -- see the note on
        # ``stored_tool_identities`` above, and the explicit disclaimer in
        # ``find_externalized_tool_result_content_for_call``.
        #
        # The invariant that actually makes the bypass safe: EVERY identity
        # in the advanced prefix is exact-matched -- role, normalized
        # content, tool_call_id and tool_calls together -- to a durable row,
        # and at least one of them is a durable tool row carrying an id.
        # ``matches_sanitized_tail`` and ``matches_raw_tail`` match the whole
        # prefix against the durable tail suffix;
        # ``matches_tool_anchored_stale_window`` matches it against a
        # contiguous durable window; ``candidate_ends_with_``
        # ``replayed_tool_result`` requires the durable tool pair plus
        # durable contentless assistants. Nothing outside the durable set is
        # ever consumed here, so a genuinely new turn -- including one that
        # reuses an id but produces a different result -- cannot be skipped:
        # it falls through to the ambiguous-delta path and is persisted
        # (#259: visible duplication beats silent loss). The one accepted
        # residual is a byte-identical repeat; see ``stored_tool_identities``.
        #
        # That invariant depends on every advanced identity being LOSSLESS,
        # so a lossy-redacted prefix is excluded here as well as from
        # ``stored_tool_identities``: this guard is what also withholds the
        # bypass from ``matches_tool_anchored_stale_window``, which window
        # matches ``stored_tail`` directly and never consults that set.
        # Pinned by
        # ``test_reused_tool_call_id_with_lossy_redacted_result_is_persisted_not_replayed``
        # and, for the call-arguments half of the identity, by
        # ``test_lossy_redacted_tool_call_arguments_are_not_replay_proof``.
        #
        # Persisted-output markers are excluded: their identity is recovered
        # from an external file, so it is not a durable-row match and gets
        # its own proof terms above.
        has_tool_id_anchored_replay = (
            not candidate_has_persisted_marker
            and candidate_has_tool_anchor
            and not candidate_has_lossy_redacted_replay_identity
            and (
                matches_sanitized_tail
                or matches_raw_tail
                or matches_tool_anchored_stale_window
                or candidate_ends_with_replayed_tool_result
            )
        )

        has_persisted_marker_specific_replay_evidence = (
            not candidate_has_persisted_marker
            or has_durable_persisted_marker_suffix_replay
            or matches_durable_persisted_output_full_replay
            or has_inline_generation_cleanup_replay
            or has_inline_persisted_generation_suffix_replay
            or has_persisted_marker_singleton_replay
            or has_raw_persisted_marker_exact_replay
        )
        has_effective_full_replay = (
            has_persisted_marker_specific_replay_evidence
            and matches_sanitized_tail
            and len(candidate_prefix) >= effective_session_count
            and (
                candidate_has_system
                or (effective_session_count > 1 and not sanitized_tail_collapsed)
                or has_quarantined_singleton_replay
                or has_filtered_full_replay
            )
        )

        has_scaffold_evidence = any(
            id(msg) in scaffold_ids for msg in candidate_messages
        )
        has_raw_full_replay = (
            has_persisted_marker_specific_replay_evidence
            and matches_raw_tail
            and not has_scaffold_evidence
            and len(candidate_messages) >= raw_session_count
            and raw_session_count > 1
        )
        has_preserved_objective_scaffold = any(id(msg) in objective_ids for msg in candidate_messages)
        candidate_suffix_has_user_turn = any(identity[0] == "user" for identity in candidate_prefix)
        has_scaffold_suffix_replay = (
            has_persisted_marker_specific_replay_evidence
            and matches_sanitized_tail
            and has_preserved_objective_scaffold
            and not candidate_suffix_has_user_turn
        )
        has_raw_cleanup_replay = (
            has_persisted_marker_specific_replay_evidence
            and matches_raw_tail
            and has_scaffold_evidence
            and cursor < len(messages)
            and len(candidate_prefix) >= max(1, effective_fresh_tail_count)
            and raw_suffix_needs_cleanup_equivalence
        )

        candidate.has_tool_id_anchored_replay = has_tool_id_anchored_replay
        candidate.has_effective_full_replay = has_effective_full_replay
        candidate.has_raw_full_replay = has_raw_full_replay
        candidate.has_scaffold_suffix_replay = has_scaffold_suffix_replay
        candidate.has_raw_cleanup_replay = has_raw_cleanup_replay

    def _literal_pruned_replay_identity(
        self, run: _TailReplayRun, msg: Dict[str, Any],
    ) -> tuple[str, str, str, str, str]:
        if type(msg) is not dict:
            return self._message_replay_identity(msg, allow_pruned_tool_alias=False)
        fields = tuple(map(msg.get, _REPLAY_IDENTITY_FIELDS))
        role, content, calls, *labels = fields
        # A message can change after pruned_source_ids was prepared. Admit only
        # literal tool rows with immutable labels and no calls (hence no projection).
        if (type(role) is not str or role != "tool"
                or type(content) is not str or content != _HERMES_PRUNED_TOOL_PLACEHOLDER
                or (calls is not None and not (type(calls) is list and not calls))
                or any(label is not None and type(label) is not str for label in labels)):
            return self._message_replay_identity(msg, allow_pruned_tool_alias=False)
        inputs = (role, content, None if calls is None else (), *labels)
        entry = run.literal_pruned_identities.get(id(msg))
        if entry is not None and entry[0] == inputs:
            return entry[1]
        snapshot = dict(zip(_REPLAY_IDENTITY_FIELDS, inputs))
        if calls is not None:
            snapshot["tool_calls"] = []
        identity = self._message_replay_identity(
            snapshot, allow_pruned_tool_alias=False)
        run.literal_pruned_identities[id(msg)] = (inputs, identity)
        return identity

    def _find_reconciled_cursor_for_store_tail(
        self, messages: List[Dict[str, Any]], stored_tail: list[tuple[str, str, str, str, str]], **kwargs,
    ) -> int | None:
        """The restart cursor walk. T1-657: a walk that read whole-list facts re-reads, once, the fields of
        every row those facts read; if a row changed during the walk, the walk runs again on the
        per-candidate loop (#2959), which reads each row on every candidate."""
        runs: list[_TailReplayRun] = []
        started = time.perf_counter()
        cursor = self._walk_store_tail(messages, stored_tail, runs=runs, **kwargs)
        run = runs[0] if runs else None
        facts = run.walk_facts if run else None
        # A walk that switched to the loop part-way (a digit-limit change) was checked at the switch.
        if facts and (run.walk_facts_stale if run.walk_projection is not facts else not facts.rows_unchanged()):
            self._walk_reruns = getattr(self, "_walk_reruns", 0) + 1
            logger.info("LCM restart walk ran again on the per-candidate loop: a row changed during the walk "
                        "(session=%s incoming=%d cursor=%s)", self._session_id, len(messages), cursor)
            cursor = self._walk_store_tail(messages, stored_tail, per_candidate_loop=True, **kwargs)
        self._walk_seconds = getattr(self, "_walk_seconds", 0.0) + time.perf_counter() - started  # #2924 status
        return cursor

    def _walk_store_tail(
        self,
        messages: List[Dict[str, Any]],
        stored_tail: list[tuple[str, str, str, str, str]],
        *,
        stored_tail_rows: list[Dict[str, Any]] | None = None,
        allow_empty_prefix: bool,
        session_count: int,
        raw_session_count: int,
        allow_session_end_replay_proof: bool = False,
        content_cut: int | None = None,
        cut_budget: int | None = None,
        uid_cursor: int = 0,
        per_candidate_loop: bool = False,
        runs: list | None = None,
    ) -> int | None:
        run = _TailReplayRun(
            messages=messages,
            stored_tail=stored_tail,
            stored_tail_rows=stored_tail_rows,
            allow_session_end_replay_proof=allow_session_end_replay_proof,
            raw_session_count=raw_session_count,
        )
        self._prepare_tail_replay_run(run)
        if per_candidate_loop:
            run.walk_projection = False
        if runs is not None:
            runs.append(run)
        messages = run.messages
        active_identity = run.active_identity
        pruned_source_ids = run.pruned_source_ids
        sanitized_replay_tail = run.sanitized_replay_tail
        native_recovery_snapshot_digests = run.native_recovery_snapshot_digests
        native_prefix_digests = run.native_prefix_digests
        empty_prefix_cursor: int | None = None
        skipped = 0
        native_cursor = None
        cuts_left = len(messages) + 1 if cut_budget is None else cut_budget
        for cursor in range(len(messages), -1, -1):
            native_recovery_snapshot_digest = native_prefix_digests.get(cursor, "")
            if (
                native_recovery_snapshot_digest
                and native_recovery_snapshot_digest
                in native_recovery_snapshot_digests
            ):
                native_cursor = cursor
                break
            if content_cut is not None and cursor > content_cut:
                continue
            if not cuts_left:
                skipped += 1
                continue
            cuts_left -= 1
            candidate_messages = messages[:cursor]
            candidate = _TailReplayCandidate(cursor=cursor, candidate_messages=candidate_messages)
            if run.walk_projection and run.walk_projection.digit_limit != sys.get_int_max_str_digits():
                # The limit changed while the previous candidate read the facts: that answer may be stale.
                run.walk_facts_stale = True
            self._project_replay_candidate(run, candidate)
            candidate_visible_messages = candidate.candidate_visible_messages
            filtered_candidate_placeholders = candidate.filtered_candidate_placeholders
            candidate_has_scaffold_evidence = candidate.candidate_has_scaffold_evidence
            candidate_has_quarantined_replay_evidence = candidate.candidate_has_quarantined_replay_evidence
            candidate_identity_messages = candidate.candidate_identity_messages
            candidate_visible_prefix = candidate.candidate_visible_prefix
            candidate_prefix = candidate.candidate_prefix
            if not candidate_prefix:
                empty_prefix_cursor = cursor
                if allow_empty_prefix and (
                    not filtered_candidate_placeholders
                    or candidate_has_scaffold_evidence
                    or candidate_has_quarantined_replay_evidence
                ):
                    return cursor
                continue

            if candidate.walk_counts is not None:  # #2924 2b: the walk projection's literal lists
                literal_visible_prefix, literal_prefix = run.walk_projection.buffers[2], run.walk_projection.buffers[5]
            else:
                literal_visible_prefix = [
                    self._literal_pruned_replay_identity(run, msg)
                    if id(msg) in pruned_source_ids else active_identity(msg)
                    for msg in candidate_visible_messages
                ]
                literal_by_id = {id(msg): identity for msg, identity in zip(candidate_visible_messages, literal_visible_prefix)}
                literal_prefix = [literal_by_id[id(msg)] for msg in candidate_identity_messages]
            candidate.literal_prefix = literal_prefix
            self._collect_replay_anchors(run, candidate)
            matches_sanitized_tail = candidate.matches_sanitized_tail
            matches_raw_tail = candidate.matches_raw_tail
            has_durable_compacted_snapshot_replay = candidate.has_durable_compacted_snapshot_replay
            candidate_ends_with_replayed_tool_result = candidate.candidate_ends_with_replayed_tool_result
            matches_tool_anchored_stale_window = candidate.matches_tool_anchored_stale_window
            matches_visible_sanitized_tail = (
                filtered_candidate_placeholders
                and bool(candidate_visible_prefix)
                and len(candidate_visible_prefix) <= len(sanitized_replay_tail)
                and self._matches_store_tail_suffix(sanitized_replay_tail, candidate_visible_prefix, literal_visible_prefix)
            )
            matches_visible_raw_tail = (
                filtered_candidate_placeholders
                and bool(candidate_visible_prefix)
                and self._matches_store_tail_suffix(stored_tail, candidate_visible_prefix, literal_visible_prefix)
            )
            early_candidate_has_unrecoverable_persisted_marker = any(
                (text := run.persisted_marker_text(msg))
                and recover_hermes_persisted_output_with_file_stat(
                    text,
                    hermes_home=self._hermes_home,
                )
                is None
                for msg in candidate_identity_messages
            ) if candidate.walk_counts is None else any(
                # #2924 2b: only marker rows, in order; each file stat still runs live.
                recover_hermes_persisted_output_with_file_stat(text, hermes_home=self._hermes_home) is None
                for text in run.walk_projection.marker_texts(candidate.walk_counts[1])
            )
            if (matches_visible_sanitized_tail or matches_visible_raw_tail) and not early_candidate_has_unrecoverable_persisted_marker:
                return cursor
            self._collect_persisted_replay_evidence(run, candidate)
            matches_durable_persisted_output_full_replay = candidate.matches_durable_persisted_output_full_replay
            candidate_has_unrecoverable_persisted_marker = candidate.candidate_has_unrecoverable_persisted_marker
            matches_inline_generation_cleanup_tail = candidate.matches_inline_generation_cleanup_tail
            if (
                not matches_sanitized_tail
                and not matches_raw_tail
                and not candidate_ends_with_replayed_tool_result
                and not matches_tool_anchored_stale_window
                and not matches_inline_generation_cleanup_tail
                and not matches_durable_persisted_output_full_replay
                and not has_durable_compacted_snapshot_replay
            ):
                if (cursor == raw_session_count == len(stored_tail) == len(stored_tail_rows or ()) == len(candidate_prefix)
                        and not candidate_has_unrecoverable_persisted_marker
                        and self._matches_session_with_missing_tool_names(
                            candidate_messages, candidate_prefix, stored_tail_rows, stored_tail)):
                    return cursor
                continue

            self._collect_singleton_replay_evidence(run, candidate)
            has_externalized_singleton_replay = candidate.has_externalized_singleton_replay
            has_persisted_marker_singleton_replay = candidate.has_persisted_marker_singleton_replay
            has_durable_persisted_marker_suffix_replay = candidate.has_durable_persisted_marker_suffix_replay
            has_inline_generation_cleanup_replay = candidate.has_inline_generation_cleanup_replay
            has_inline_persisted_generation_suffix_replay = candidate.has_inline_persisted_generation_suffix_replay
            if candidate_has_unrecoverable_persisted_marker:
                continue
            self._complete_replay_evidence(run, candidate)
            has_tool_id_anchored_replay = candidate.has_tool_id_anchored_replay
            has_effective_full_replay = candidate.has_effective_full_replay
            has_raw_full_replay = candidate.has_raw_full_replay
            has_scaffold_suffix_replay = candidate.has_scaffold_suffix_replay
            has_raw_cleanup_replay = candidate.has_raw_cleanup_replay
            if (
                has_effective_full_replay
                or has_externalized_singleton_replay
                or has_persisted_marker_singleton_replay
                or has_durable_persisted_marker_suffix_replay
                or matches_durable_persisted_output_full_replay
                or has_inline_generation_cleanup_replay
                or has_inline_persisted_generation_suffix_replay
                or has_tool_id_anchored_replay
                or has_raw_full_replay
                or has_scaffold_suffix_replay
                or has_raw_cleanup_replay
                or has_durable_compacted_snapshot_replay
            ):
                return cursor
        if skipped:
            logger.info("LCM UID cut budget exhausted: uid_cursor=%d cuts_skipped=%d", uid_cursor, skipped)
        if native_cursor is not None:
            return native_cursor
        return empty_prefix_cursor if allow_empty_prefix and not skipped else None

    def _record_ingest_reconciliation(
        self,
        *,
        action: str,
        reason: str,
        cursor: int,
        incoming: int,
        session_count: int,
        stored_tail_count: int,
        effective_incoming: int | None = None,
    ) -> None:
        self._last_ingest_reconciliation = {
            "action": action,
            "reason": reason,
            "cursor": cursor,
            "incoming": incoming,
            "session_count": session_count,
            "stored_tail_count": stored_tail_count,
        }
        if effective_incoming is not None:
            self._last_ingest_reconciliation["effective_incoming"] = effective_incoming

    def _effective_replay_identities(
        self,
        messages: List[Dict[str, Any]],
    ) -> list[tuple[str, str, str, str, str]]:
        occurrences, _v4 = self._replay_occurrences(messages)
        return [
            identity
            for msg, (_entry, identity) in zip(messages, occurrences)
            if identity is not None
            and not self._matches_ignore_message_patterns(msg)
        ]

    def _is_suspicious_stale_no_overlap_snapshot(
        self,
        incoming_identities: list[tuple[str, str, str, str, str]],
        stored_tail: list[tuple[str, str, str, str, str]],
        stored_head: list[tuple[str, str, str, str, str]],
    ) -> bool:
        """Return true for short stale snapshots with no durable-tail overlap.

        A restarted gateway can hand LCM a stale, short in-memory snapshot from
        the beginning of a longer session.  When that snapshot has no overlap
        with the durable tail, appending it as a delta creates duplicate rows.
        Fail closed only when the short batch is proven stale by matching the
        contiguous durable-store prefix; singleton no-overlap deltas remain
        ambiguous and are preserved.
        """
        if len(incoming_identities) <= 1:
            return False
        if incoming_identities[0][0] != "system":
            return False
        if not stored_tail or len(incoming_identities) >= len(stored_tail):
            return False
        if set(incoming_identities).intersection(stored_tail):
            return False
        if len(incoming_identities) > len(stored_head):
            return False
        return stored_head[: len(incoming_identities)] == incoming_identities

    def _is_own_home_store(self, home: str) -> bool:
        """Whether the bound store is ``<home>/lcm.db`` itself and not configured for sharing."""
        if not home or getattr(self._config, "allow_shared_database", False):
            return False
        identity = getattr(self._store, "db_identity", "") or str(getattr(self._store, "db_path", "") or "")
        if not identity:
            return False
        try:
            return str(Path(identity).resolve()) == str(Path(home).resolve() / "lcm.db")
        except (OSError, RuntimeError, ValueError):
            return False

    def _durable_proof_home_matches(self, payload: Mapping[str, Any], current_home: str) -> bool:
        """#3925: accept a proof written for ``current_home``, for a link/alias to the same directory,
        or for an unshared own-home ``<home>/lcm.db`` store after the home folder moved or was copied."""
        proof_home = payload.get("hermes_home")
        if proof_home == current_home:
            return True
        if not isinstance(proof_home, str) or not proof_home or not current_home:
            return False
        try:
            if Path(proof_home).samefile(Path(current_home)):
                return True
        except OSError:
            pass
        return payload.get("own_store") is True and self._is_own_home_store(current_home)

    def _durable_commit_proof_payload(
        self, session_id: str | None = None, *, binding: dict | None = None, reowned: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """The bound session's own durable compaction-commit proof, else None."""
        effective_session_id = session_id or self._session_id
        prefix = _COMPACTION_COMMIT_PROOF_METADATA_PREFIX
        if reowned:
            prefix = reowned_emission_prefix(prefix)
        payload = self._store.read_metadata_json(self._replay_snapshot_metadata_key(prefix, effective_session_id))
        if not isinstance(payload, dict) or payload.get("version") not in (2, 3, _COMPACTION_COMMIT_PROOF_VERSION):
            return None
        current_home = (
            binding["hermes_home"] if binding is not None and "hermes_home" in binding
            else str(getattr(self, "_hermes_home", "") or "")
        )
        if not self._durable_proof_home_matches(payload, current_home):
            return None
        conversation_id = (
            binding["conversation_id"] if binding is not None else getattr(self, "_conversation_id", "") or ""
        )
        if payload.get("conversation_id") != conversation_id:
            return None
        if binding is None:
            binding = self._emission_binding(effective_session_id)
        reset_epoch = binding["reset_epoch"]
        # Same rule as bind_session's frontier resume: nothing from before a
        # lifecycle reset of this conversation proves the current list.
        if reset_epoch is not None and float(payload.get("created_at") or 0) <= reset_epoch:
            return None
        payload = dict(payload)
        proof_home = payload.get("hermes_home")
        moved_home = proof_home != current_home
        original_binding = {**binding, "hermes_home": proof_home} if moved_home else binding
        # A version-3 wire record with descriptor_version 4 is relabelled 4 for
        # every consumer; a bound top-level version 4 (pre-#517 main) still counts.
        # A version-2 record keeps its exact-identity hashes: never relabelled.
        wire = (payload.get("version"), payload.get("descriptor_version"))
        has_descriptors = (
            (wire[0] == _COMPACTION_COMMIT_PROOF_VERSION
             or wire == (_COMPACTION_COMMIT_PROOF_WIRE_VERSION, _COMPACTION_COMMIT_PROOF_VERSION))
            and self._emission_proof_matches_binding(payload, original_binding)
            and isinstance(payload.get("emissions"), list)
        )
        if has_descriptors:
            payload["version"] = _COMPACTION_COMMIT_PROOF_VERSION
            emissions = [item for item in payload["emissions"] if _descriptor_shape_is_well_formed(item)]
            if len(emissions) != len(payload["emissions"]):
                logger.debug("LCM durable proof dropped %d malformed emission descriptors", len(payload["emissions"]) - len(emissions))
            if moved_home:
                emissions = [
                    {**item, "scope": {**item["scope"], "hermes_home": current_home}}
                    for item in emissions
                    if item["scope"] == original_binding
                ]
            payload["emissions"] = emissions
            for key in ("effective_sha256", "scaffold_sha256"):  # this reader's projection digests
                if f"{key}_v4" in payload:
                    payload[key] = payload[f"{key}_v4"]
        elif wire[0] == _COMPACTION_COMMIT_PROOF_VERSION:
            return None  # a pre-#517 version-4 record not bound here proves nothing
        else:
            payload["emissions"] = []
        if moved_home:
            payload["hermes_home"] = current_home
        return payload

    def _load_compression_carry_ranges(
        self, session_id: str | None = None, with_anchor: bool = True,
        *, own_only: bool = False,
    ) -> list[tuple[str, int, int]]:
        """Load proof-backed parent ranges still visible in this segment, plus (#436 R7) the verified
        ancestors' rows this segment's ingest recognised as replays."""
        try:
            payload = self._durable_commit_proof_payload(session_id) or {}
            anchored = self._identity_anchor_carry_ranges() if with_anchor and session_id in (None, self._session_id) else []
            if (not payload and session_id in (None, self._session_id)
                    and self._session_id and self._conversation_id != self._session_id):
                try:
                    predecessors = self._rotation_predecessor_session_ids(self._session_id)
                    if predecessors and self._conversation_id not in predecessors:
                        proof = self._provisional_rebind_proof(predecessors)
                        if proof and not own_only:
                            provisional = [
                                (source, start, end) for source, start, end in proof.get("carry_ranges") or ()
                                if source in predecessors
                            ]
                            payload = {"carry_ranges": self._coalesce_compression_carry_ranges(provisional)}
                except Exception:
                    logger.debug("LCM provisional carry-range load failed", exc_info=True)
            return self._coalesce_compression_carry_ranges(
                list(payload.get("carry_ranges") or []) + anchored
            )
        except Exception:
            logger.debug("LCM compression carry-range load failed", exc_info=True)
            return []

    @staticmethod
    def _coalesce_compression_carry_ranges(
        ranges,
    ) -> list[tuple[str, int, int]]:
        """Normalize and merge overlapping or adjacent ranges per source session."""
        normalized = sorted(
            (str(source), int(start), int(end))
            for source, start, end in ranges
            if source and 0 <= int(start) < int(end)
        )
        coalesced: list[tuple[str, int, int]] = []
        for source, start, end in normalized:
            if coalesced and source == coalesced[-1][0] and start <= coalesced[-1][2]:
                previous_source, previous_start, previous_end = coalesced[-1]
                coalesced[-1] = (
                    previous_source,
                    previous_start,
                    max(previous_end, end),
                )
            else:
                coalesced.append((source, start, end))
        return coalesced

    def _cursor_from_durable_commit_proof(
        self, messages, allow_replaced_tail: Optional[list] = None, *, payload=None, **options
    ) -> Optional[int]:
        """``_walk_durable_commit_proof``; where that proves nothing, the digests of a proof without the key ``quoted_marks`` are
        read once more as an older version wrote them. Else the first start after an update stores untimed replies again. Which
        proof it was is kept for ``_remapped_output_metadata``, which reads its digests too."""
        self._proof_read_with_marks_as_files = None
        try:
            payload = self._durable_commit_proof_payload() if payload is None else payload
        except Exception:
            logger.debug("LCM durable compaction-commit proof load failed", exc_info=True)
            return None
        cursor = self._walk_durable_commit_proof(messages, allow_replaced_tail, payload=payload, **options)
        if cursor is None and self._quotes_marks_behind_an_older_proof(messages, payload):
            token = _QUOTED_MARKS_AS_FILES.set(True)
            try:
                if allow_replaced_tail:
                    allow_replaced_tail.clear()
                cursor = self._walk_durable_commit_proof(messages, allow_replaced_tail, payload=payload, **options)
                if cursor is not None:
                    self._proof_read_with_marks_as_files = payload.get("created_at")
            finally:
                _QUOTED_MARKS_AS_FILES.reset(token)
        return cursor

    def _quotes_marks_behind_an_older_proof(self, messages, payload=None) -> bool:
        """Whether a message quotes a file mark and the last compaction's proof is of a version that took it for the file."""
        if not any(has_embedded_externalized_placeholder(normalize_content_value(m.get("content")) or "") for m in messages):
            return False
        try:
            payload = self._durable_commit_proof_payload() if payload is None else payload
        except Exception:
            return False
        return payload is not None and "quoted_marks" not in payload

    def _grown_behind_a_quoted_mark(self, message) -> bool:
        """In the old reading a text that quotes a mark is the file, whatever stands behind the quotation. Read as itself it is
        longer than each stored row of its time (a long one as its file has it) when Hermes joined new words to it."""
        if not _QUOTED_MARKS_AS_FILES.get() or message.get("role") != "user" or not has_embedded_externalized_placeholder(
                normalize_content_value(message.get("content")) or "") or (at := _clock(message)) is None:
            return False
        rows = self._store.find_rows_by_observed_at(
            str(self._conversation_id or ""), [str(self._session_id), *self._identity_anchor_chain()], [at])
        token = _QUOTED_MARKS_AS_FILES.set(False)
        try:
            # A failed turn can end with the file mark itself. Hermes appends to that short text, not the
            # restored paste, so even the joined message can be much shorter than the stored original.
            identity = self._message_replay_identity(message)
            if any(row.get("role") == "user" and isinstance(mark := row.get("content"), str) and _mark_stands_alone(mark)
                   and identity[1].startswith(mark + "\n\n") for row in rows):
                return True
            held = [len(self._message_replay_identity(row, stored_row=True)[1]) for row in rows if row.get("role") == "user"]
            return bool(held) and len(identity[1]) > max(held)
        finally:
            _QUOTED_MARKS_AS_FILES.reset(token)

    def _walk_durable_commit_proof(
        self, messages, allow_replaced_tail: Optional[list] = None, *, payload, provisional_owners=(),
        emitted_only: bool = False,
    ) -> Optional[int]:
        """Cursor proven by the last compaction's durable output proof, else None.

        The host prefix must carry exactly the compress() output's non-scaffold
        identities in order (a merged carrier keeps its glued row's identity),
        and every row stored after that compaction must follow in order.
        ``allow_replaced_tail`` (the empty rotation child's list, #519) admits a
        last output position the host replaced (see ``_replaced_carry_tail``);
        the accepted carry range is appended to it.
        """
        try:
            if payload is None:
                return None

            def proof_identity(message, **kwargs):
                identity = message if isinstance(message, tuple) else self._message_replay_identity(
                    message, strip_carrier=False, **kwargs
                )
                # rc3 (version 2) hashed exact identities.
                return _proof_user_identity(identity) if payload.get("version") != 2 else identity

            projection, occurrences = self._occurrence_replay_identities(messages, payload, restore_objective=True)
            recent_tools = _hermes_salvage_protected_positions(messages)

            target = list(payload.get("effective_sha256") or [])
            keys = payload.get("filtered_row_keys")
            if keys is not None:  # #1013: an ignored-row cleanup proof also binds each row's host key
                observed = [_host_row_key(m) for m, identity in zip(messages, occurrences) if identity is not None]
                if None in keys or len(keys) != len(target) or observed[:len(keys)] != [list(k) for k in keys]:
                    return None
            droppable = list(payload.get("droppable") or [])
            skip_landing = list(payload.get("skip_landing") or [])
            summary_index = payload.get("native_summary_index")
            native = bool(payload.get("native") and summary_index is not None and len(droppable) == len(target))
            skip_metadata_valid = len(skip_landing) == len(target)
            matched = 0
            index = composite = 0
            n = len(messages)
            if not target:
                # A scaffold-only output (fresh_tail_count=0): the proof covers exactly
                # the emitted scaffold rows, in order (#484 items 11k, 11l).
                scaffold = list(payload.get("scaffold_sha256") or [])
                if not scaffold or n < len(scaffold):
                    return None
                for message, digest, entry in zip(messages, scaffold, projection.entries):
                    span = entry.generated_span  # legacy proof: an objective head with a merged row (F3')
                    span = self._legacy_objective_head(message) if span is None and payload.get("version") != 4 else span
                    emitted = message if occurrences[index] is None else {**message, "content": span}
                    if (occurrences[index] is not None and span is None) or (
                        _commit_proof_identity_digest(proof_identity(emitted)) != digest
                    ):
                        return None
                    if occurrences[index] is not None:
                        composite = index + 1  # the host merged a new row into it (#499): stored whole, matched below
                        break
                    index += 1
            while index < n and matched < len(target):
                identity = occurrences[index]
                index += 1
                if identity is None:
                    continue
                identity = proof_identity(identity)
                # A digest-less redaction (password_assignment) is not identity:
                # different same-length secrets share it, so it proves nothing.
                if _has_lossy_redacted_identity(identity):
                    return None
                digest = _commit_proof_identity_digest(identity)
                if digest == target[matched] and matched == len(target) - 1 and self._grown_behind_a_quoted_mark(messages[index - 1]):
                    index -= 1  # as in #535, where the old reading took the question and the words behind it for one file
                    matched += 1
                    break
                if digest != target[matched] and matched == len(target) - 1 and _merge_append_cut(
                    identity, lambda head: _commit_proof_identity_digest(proof_identity(head)) == target[matched]
                ):
                    index -= 1  # #535: a new user row merged behind the last output row: stored whole
                    matched += 1
                    break
                if digest != target[matched] and matched == len(target) - 1 and (
                    allow_replaced_tail is not None and not native and identity[0] == "user" and tuple(identity[2:]) == ("", "", "")
                ):
                    index -= 1  # #519: the host may have replaced the last carried user row (checked below)
                    break
                if digest != target[matched]:
                    if not native:
                        return None
                    try:
                        next_match = target.index(digest, matched + 1)
                    except ValueError:
                        next_match = None
                    gap_is_droppable = next_match is not None and all(
                        droppable[matched:next_match]
                    )
                    safe_landing = (
                        gap_is_droppable
                        and skip_metadata_valid
                        and skip_landing[next_match]
                    )
                    if safe_landing:
                        matched = next_match + 1
                        continue
                    if matched <= int(summary_index):
                        return None
                    index -= 1
                    matched = len(target)
                    break
                matched += 1
            if matched == len(target) - 1 and allow_replaced_tail is not None and not native and (
                index < n or occurrences[-1] is not None  # a list ending on the last matched row
            ):
                replaced = self._replaced_carry_tail(
                    payload, lambda row: _commit_proof_identity_digest(proof_identity(row, stored_row=True))
                )
                if replaced is not None:  # #519: that position and every later row are stored as new
                    allow_replaced_tail.append(replaced)
                    matched += 1
            safe_trailing_skip = (
                native
                and skip_metadata_valid
                and matched > int(summary_index)
                and all(droppable[matched:])
            )
            if matched != len(target) and not safe_trailing_skip:
                return None
            if emitted_only:
                return index
            while index < n and occurrences[index] is None and projection.entries[index].kind == "recovery":
                index += 1
            _QUOTED_MARKS_AS_FILES.set(False)  # the stored rows behind the output are read as they are now
            after_store_id = int(payload.get("last_store_id") or 0)
            while True:
                page = self._store.get_session_messages_after(
                    self._session_id,
                    after_store_id=after_store_id,
                )
                if not page:
                    break
                self._load_host_rewrite_overrides(page)
                for row in page:
                    # Only the provisional-tail extension excludes delegate writes. The
                    # regular proof walk continues to account for all stored rows.
                    if row["conversation_id"] in provisional_owners and row["source"] == _DELEGATE_SOURCE:
                        continue
                    while provisional_owners and index < n and self._is_ignored_without_row(messages[index], row):
                        index += 1
                    if index >= n:
                        return None
                    identity = proof_identity(
                        messages[index], stored_row=index + 1 == composite,
                        allow_pruned_tool_alias=index not in recent_tools)
                    if _has_lossy_redacted_identity(identity) or not any(
                        identity == proof_identity(row, stored_row=True, with_host_rewrite=True,
                                                   allow_pruned_tool_alias=alias)
                        for alias in (False, True)
                    ):
                        return None
                    index += 1
                after_store_id = int(page[-1]["store_id"])
            return index
        except Exception:
            logger.debug("LCM durable compaction-commit proof load failed", exc_info=True)
            return None

    def _replaced_carry_tail(self, payload, digest_of) -> Optional[tuple]:
        """#519 R1: the last carry range when its end row is the parent row the host replaced at the
        last output position (Hermes' persist step rewrote the merged dangling prompt to the new one):
        a user row whose proof digest is the proof's last target, and the child owns no row after
        the proof. Else None."""
        ranges = self._coalesce_compression_carry_ranges(payload.get("carry_ranges") or [])
        last_store_id = int(payload.get("last_store_id") or 0)
        if not ranges or self._store.get_session_messages_after(self._session_id, after_store_id=last_store_id, limit=1):
            return None
        source, start, end = max(ranges, key=lambda item: item[2])
        row = next(iter(self._store.get_range(source, end, end)), None)
        target = list(payload.get("effective_sha256") or [])
        return (source, start, end) if row and row.get("role") == "user" and target and digest_of(row) == target[-1] else None

    def _rewrite_own_carry_ranges(self, carry_ranges, reason: str, store_ids) -> None:
        """#519: rewrite this session's OWN raw proof record with ``carry_ranges``; the wire and
        descriptor versions, emissions and both digest twins stay as written. A failed write keeps
        the record as it was (today's carry)."""
        key = self._replay_snapshot_metadata_key(_COMPACTION_COMMIT_PROOF_METADATA_PREFIX)
        try:
            with self._ingest_evidence(), self._store.atomic(immediate=True):
                payload = self._store.read_metadata_json(key)
                # A proof another conversation wrote is never rewritten here; one without the field is this segment's own.
                owner = payload.get("conversation_id") if isinstance(payload, dict) else None
                if isinstance(payload, dict) and (not owner or owner == (self._conversation_id or "")):
                    snapshot_key = self._replay_snapshot_metadata_key("host_occurrence_snapshot")
                    snapshot = self._store.read_metadata_json(snapshot_key)
                    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                    payload["carry_ranges"] = [list(item) for item in self._coalesce_compression_carry_ranges(carry_ranges)]
                    self._store.write_metadata_json([key], json.dumps(payload, sort_keys=True))
                    # Only refresh evidence bound to the proof read under this transaction.
                    # A replaced proof must never inherit an older occurrence snapshot.
                    if isinstance(snapshot, dict) and snapshot.get("proof_sha256") == digest:
                        snapshot["proof_sha256"] = hashlib.sha256(
                            json.dumps(payload, sort_keys=True).encode()).hexdigest()
                        self._store.write_metadata_json([snapshot_key], json.dumps(snapshot, sort_keys=True))
                    logger.info("LCM rewrote the rotation child's carry ranges (%s): store ids %s", reason, store_ids)
        except Exception as exc:
            self._raise_ingest_busy(exc)
            logger.debug("LCM carry-range rewrite failed", exc_info=True)

    def _cursor_from_host_rewrite_head(self, messages, session_count: int) -> Optional[int]:
        """Head-anchored replay (#498): stored row i vs incoming i from the session start,
        with overrides, for a list extending past the session (transcript + new turn)."""
        if not 0 < session_count < len(messages):
            return None
        rows = self._store.get_session_messages(self._session_id, limit=session_count)
        self._load_host_rewrite_overrides(rows)
        if len(rows) != session_count:
            return None
        rewritten = any(self._host_rewrite_override_content(r) is not None for r in rows)
        recent_tools = _hermes_salvage_protected_positions(messages)
        for i, (row, message) in enumerate(zip(rows, messages)):
            identity = self._message_replay_identity(
                message, strip_carrier=False, allow_pruned_tool_alias=i not in recent_tools)
            stored = {self._message_replay_identity(
                row, stored_row=True, with_host_rewrite=True, allow_pruned_tool_alias=alias)
                for alias in (False, True)}
            if _has_lossy_redacted_identity(identity) or not any(
                _proof_user_identity(identity) == _proof_user_identity(form) for form in stored
            ):
                return None
            rewritten = rewritten or identity not in stored
        return session_count if rewritten else None

    def _is_lcm_emitted_head_row(self, message, frontier: int) -> bool:
        """#524 head rule: a row provably LCM's own emission for this session: bare content (no
        tool identity) that is a DAG-verified pure summary; a system row ending with the exact LCM
        note; an objective part re-rendered from a stored own-session user row <= F, then only
        verified summary parts. Never a todo row."""
        role, content = message.get("role"), message.get("content")
        if message.get("tool_calls") or message.get("tool_call_id"):  # the identity fields beyond role+content
            return False  # LCM emits bare content: a tool call or call id is never its emission (tool rows below)
        if role == "system":
            if isinstance(content, list):
                return bool(content) and isinstance(content[-1], dict) and content[-1].get("text") == self._append_lcm_note_to_content(None)
            return isinstance(content, str) and ("\n\n" + content).endswith(self._append_lcm_note_to_content(""))
        end = self._verified_lcm_summary_prefix_end(content) if role in ("user", "assistant") and isinstance(content, str) else None
        if end is not None or role not in ("user", "assistant") or not isinstance(content, str):
            return end is not None and not content[end:].strip()
        prefix, cuts = _PRESERVED_OBJECTIVE_CONTEXT_PREFIX + "\n", [len(content)]
        pos = content.find("\n\n---\n\n")
        while pos != -1:  # the objective part, then (optionally) only verified summary parts
            cuts += [pos] if self._verified_lcm_summary_prefix_end(content[pos + 7:]) == len(content) - pos - 7 else []
            pos = content.find("\n\n---\n\n", pos + 7)
        return content.startswith(prefix) and any(
            self._build_preserved_objective_summary_part(row) == content[:cut]
            for cut in cuts
            for row in self._store.find_session_rows_by_content(self._session_id, "user", content[len(prefix):cut], frontier)
        )

    def _replay_head(self, messages, start: int, frontier: int) -> tuple[int, bool]:
        """End of the LCM-emitted head rows at ``start``, and whether a DAG-verified carrier
        follows them. Shared by the #524 replay term and the #457 resume so they agree."""
        while start < len(messages) and self._is_lcm_emitted_head_row(messages[start], frontier):
            start += 1
        return start, start < len(messages) and self._generated_context_carrier_remainder(messages[start]) is not None

    def _head_lineage_rows(self, head, frontier: int, limit: int) -> Optional[list]:
        """#526: a rotation child owns no row at or below the coverage end C of the DAG-verified
        summary heading its replay, so the run it replays is its durable lineage (C, F]: the exact
        store_ids its leaf nodes hold (the parent's rows are read, never moved), in store order.
        None unless the session owns nothing <= C, every id (at most ``limit``) is stored and the
        lineage ends at F. Shared by the #524 term and the #457 resume."""
        parts = self._verified_lcm_summary_prefix(normalize_content_value(head.get("content")) or "")[1]
        covered = self._dag.coverage_end(parts) if parts else None
        if not covered or self._store.get_session_rows_through(self._session_id, covered, 1):
            return None
        ids = self._dag.leaf_source_ids_after(self._session_id, covered)
        found = self._store.get_batch(ids) if 0 < len(ids) <= limit else {}
        return [found[store_id] for store_id in ids] if ids and ids[-1] == frontier and len(found) == len(ids) else None

    def _cursor_from_frontier_bound_replay(self, messages, rows, collapse: bool = False) -> Optional[int]:
        """#524: a replay of an LCM emission a later commit superseded (its proof was replaced).
        After an LCM head this session's rows follow exactly, from a row <= F through the LAST
        durable row, in one fit; a carrier pins the first to its coverage end. A rotation child's
        run is its lineage (C, F], parent rows included (#526). Else None (persist)."""
        state = self._lifecycle.get_by_conversation(self._conversation_id)
        frontier = int(getattr(state, "current_frontier_store_id", 0) or 0)
        if state is None or str(state.current_session_id or "") != self._session_id or not (
            0 < frontier == int(self._last_compacted_store_id or 0)
        ):
            return None
        n, (h, carrier) = len(messages), self._replay_head(messages, 0, frontier)
        if h >= n or not (h or carrier):
            return None
        rows = self._collapse_merge_append_bases(rows) if collapse else rows  # #535
        starts = range(max(0, len(rows) - n + h), len(rows))  # the run ends at the last durable row
        if carrier:  # rows are the session tail: j == 0 is in range only when they are all of it
            parts = self._verified_lcm_summary_prefix(normalize_content_value(messages[h].get("content")) or "")[1]
            covered = self._dag.coverage_end(parts)
            starts = [j for j in starts if covered and int(rows[j]["store_id"]) > covered >= (int(rows[j - 1]["store_id"]) if j else 0)]
        recent_tools = _hermes_salvage_protected_positions(messages)
        ident = [self._message_replay_identity(
            m, strip_carrier=carrier and not i, allow_pruned_tool_alias=h + i not in recent_tools
        ) for i, m in enumerate(messages[h:])]
        fits = self._frontier_replay_fits(ident, rows, starts, frontier)
        above_rows = [r for r in rows if int(r["store_id"]) > frontier]
        lineage = (  # the tail holds every row above F only when it reaches a row <= F
            self._head_lineage_rows(messages[h if carrier else h - 1], frontier, (1 + collapse) * (n - h))
            if len(fits) < 2 and len(above_rows) < len(rows) else None
        )
        lineage = self._collapse_merge_append_bases(lineage) if collapse and lineage else lineage  # #535
        if lineage is not None:  # #526: a rotation child's run is its lineage (C, F], then its rows above F,
            # pinned to the first lineage row after C. If this session's own alignment fits too, the list is
            # ambiguous (identity is content, not occurrence) and the SMALLER cursor wins: both claim a prefix
            # of the list as replayed, the smaller a prefix of the larger's, so it can only re-store (dup)
            # rows the larger would skip, never skip a row the host appended (loss).
            run = lineage + above_rows
            fits = sorted(fits + self._frontier_replay_fits(ident, run, [0] if len(run) <= n - h else [], frontier))[:1]
        if fits or collapse:
            return h + fits[0] if len(fits) == 1 else None
        # #535: the raw rows fit nothing; a stored merge-append pair is then one host occurrence.
        return self._cursor_from_frontier_bound_replay(messages, rows, collapse=True)

    def _merged_pair_row(self, base, row) -> Optional[dict]:
        """#535: stored ``row`` is stored ``base`` with a user row the host merged behind it, and holds
        ``base``'s bytes: the pair as the host's list carries it (``row``; a carrier by its DAG-verified
        remainder), else None."""
        if base.get("role") != "user" or row.get("role") != "user" or (normalize_content_value(base.get("content")) or "").strip() not in (
            normalize_content_value(row.get("content")) or ""
        ):
            return None
        ident, rest = self._message_replay_identity(row, stored_row=True), self._generated_context_carrier_remainder(row)
        head = self._message_replay_identity(base, stored_row=True)
        bases = (head, (head[0], head[1].rstrip(), *head[2:]))  # the exact joiner; only B's trailing whitespace may go
        pairs = [(ident, row)] + ([((ident[0], rest, *ident[2:]), {**row, "content": rest})] if rest is not None else [])
        return next((pair for form, pair in pairs if _merge_append_cut(form, lambda prefix: prefix in bases, len(bases[1][1]))), None)

    def _collapse_merge_append_bases(self, rows) -> list:
        """#535: a stored row the next stored row holds merge-appended is one host occurrence with it
        (that row); only a comparison loses the row, never the store."""
        out: list = []
        for row in rows:
            pair = self._merged_pair_row(out[-1], row) if out else None
            out[-1:] = [pair] if pair is not None else out[-1:] + [row]
        return out

    def _frontier_replay_fits(self, ident, rows, starts, frontier: int) -> list:
        """Lengths of the runs ``ident`` replays from a start in ``starts`` (a row <= F) through the
        last of ``rows``, covering every row above F; it stops at a second fit (ambiguous)."""
        above = sum(int(r["store_id"]) > frontier for r in rows)
        starts = [j for j in starts if int(rows[j]["store_id"]) <= frontier and len(rows) - j > above]
        self._load_host_rewrite_overrides(rows)
        forms = {j: self._stored_row_forms(rows[j]) for j in range(starts[0], len(rows))} if starts else {}
        fits = []
        for j in starts:  # computed once each; a second fit is ambiguous
            if all(ident[i] in forms[j + i] and not _has_lossy_redacted_identity(ident[i]) for i in range(len(rows) - j)):
                fits.append(len(rows) - j)
                if len(fits) > 1:
                    break
        return fits

    def _reconcile_empty_store_session(self, run: _StoreCursorRun, *, uid_prefix=()) -> int:
        """Reconcile an empty session against its carry, proofs and placeholders."""
        messages = run.messages
        session_count = run.session_count
        # An empty rotation child resumed before its first ingest: its own
        # durable proof re-indexes the host's post-compaction list (#483, C7).
        replaced: list = []
        proof_cursor = self._cursor_from_durable_commit_proof(messages, allow_replaced_tail=replaced)
        if proof_cursor is not None:
            for source, start, end in replaced:  # #519 R1: the vanished parent row leaves the carry
                self._rewrite_own_carry_ranges(
                    [(s, a, b - 1 if (s, a, b) == (source, start, end) else b) for s, a, b in self._load_compression_carry_ranges(with_anchor=False)],
                    "host replaced the last carried user row", [end],
                )
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason="replayed proven post-compaction continuation in empty session",
                cursor=proof_cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=0,
                effective_incoming=proof_cursor,
            )
            return proof_cursor
        native_recovery_snapshot_digests = set(
            self._load_native_recovery_replay_snapshot_digests()
        )
        if native_recovery_snapshot_digests:
            native_prefix_digests, _, _ = self._replay_snapshot_prefix_digests(
                messages, native_recovery=True,
            )
            for cursor in range(len(messages), 0, -1):
                digest = native_prefix_digests.get(cursor, "")
                if digest not in native_recovery_snapshot_digests:
                    continue
                self._record_ingest_reconciliation(
                    action="advanced cursor",
                    reason="replayed adopted native recovery in empty rollover session",
                    cursor=cursor,
                    incoming=len(messages),
                    session_count=session_count,
                    stored_tail_count=0,
                    effective_incoming=cursor,
                )
                return cursor
        placeholder_budget = self._load_generated_ignored_placeholder_hash_counts()
        placeholder_ordinals = self._load_generated_ignored_placeholder_hash_ordinals()
        if placeholder_budget and placeholder_ordinals:
            consumed: dict[str, int] = {}
            cursor = 0
            for msg in messages:
                text = text_content_for_pattern_matching(msg.get("content")) or ""
                digest = self._active_replay_placeholder_digest(text)
                if not digest:
                    break
                consumed[digest] = consumed.get(digest, 0) + 1
                ordinal = consumed[digest]
                remaining = int(placeholder_budget.get(digest, 0) or 0)
                if remaining <= 0 or ordinal not in placeholder_ordinals.get(digest, set()):
                    break
                cursor += 1
            if cursor > 0:
                self._record_ingest_reconciliation(
                    action="advanced cursor",
                    reason="replayed generated placeholders in empty session",
                    cursor=cursor,
                    incoming=len(messages),
                    session_count=session_count,
                    stored_tail_count=0,
                    effective_incoming=cursor,
                )
                return cursor
        # A provisional proof can establish coverage without authorizing the empty child to rewrite it.
        stale = self._load_compression_carry_ranges(with_anchor=False, own_only=True)
        if stale:
            if uid_prefix:
                # The UID cursor wins over this fallback's zero. Keep the parent
                # rows it skips and let #519 R2 re-store the unmatched suffix.
                kept = self._coalesce_compression_carry_ranges(
                    (row["session_id"], row["store_id"] - 1, row["store_id"])
                    for row in uid_prefix
                    if row is not None and any(
                        row["session_id"] == source and start < row["store_id"] <= end
                        for source, start, end in stale
                    )
                )
                if kept != stale:
                    self._rewrite_own_carry_ranges(kept, "empty child replays UID-bound carry", kept)
            else:  # #519 R2: publication owns only the re-stored copies
                self._rewrite_own_carry_ranges([], "empty child re-stores its list", [(a + 1, b) for _s, a, b in stale])
        return 0

    def _reconcile_unmatched_store_history(self, run: _StoreCursorRun) -> int:
        """Resolve stale snapshots, late proof and retirement after no tail match."""
        messages = run.messages
        allow_session_end_replay_proof = run.allow_session_end_replay_proof
        session_count = run.session_count
        tail_limit = run.tail_limit
        stored_tail = run.stored_tail
        incoming_identities = self._effective_replay_identities(messages)
        stored_head_rows = self._store.get_session_messages(
            self._session_id,
            limit=tail_limit,
        )
        stored_head = [self._message_replay_identity(row, stored_row=True) for row in stored_head_rows]
        # Stale-snapshot proof uses the raw durable prefix.  Ignore-message
        # filters may suppress noisy rows for tail reconciliation, but filtered
        # history alone must not create replay evidence for skipping a batch.
        incoming_has_unproofed_raw_persisted_marker = any(
            str(msg.get("role") or "") == "tool"
            and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
            and recover_hermes_persisted_output_with_file_stat(
                normalize_content_value(msg.get("content")) or "",
                hermes_home=self._hermes_home,
            )
            is None
            for msg in messages
        )
        if (
            not incoming_has_unproofed_raw_persisted_marker
            and self._is_suspicious_stale_no_overlap_snapshot(
                incoming_identities,
                stored_tail,
                stored_head,
            )
        ):
            self._record_ingest_reconciliation(
                action="skipped batch",
                reason="skipped stale no-overlap snapshot",
                cursor=len(messages),
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(incoming_identities),
            )
            logger.warning(
                "LCM skipped stale no-overlap snapshot after existing-session bind: session=%s incoming=%d effective_incoming=%d stored_tail=%d session_count=%d",
                self._session_id,
                len(messages),
                len(incoming_identities),
                len(stored_tail),
                session_count,
            )
            return len(messages)

        proof_cursor = self._cursor_from_durable_commit_proof(messages)
        if proof_cursor is not None:
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason="replayed proven post-compaction continuation",
                cursor=proof_cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=proof_cursor,
            )
            return proof_cursor
        if self._retire_stale_durable_proof(messages):
            # #671: reconcile again as a store with no proof does. Only a replay of stored rows confirms the
            # retirement; any other outcome (a skipped batch, a scaffold-only prefix) is today's decision below.
            cursor = self._reconcile_ingest_cursor_from_store(
                messages, allow_session_end_replay_proof=allow_session_end_replay_proof,
                ingest_drop_decisions=run.ingest_drop_decisions, original_messages=run.original_messages,
            )
            recon = self._last_ingest_reconciliation
            if cursor > 0 and recon.get("action") == "advanced cursor" and str(recon.get("reason") or "").startswith("replayed "):
                recon["reason"] += " past a stale commit proof"
                return cursor
            self._retired_durable_proof = None

        self._record_ingest_reconciliation(
            action="persisted batch",
            reason="persisted ambiguous delta",
            cursor=0,
            incoming=len(messages),
            session_count=session_count,
            stored_tail_count=len(stored_tail),
            effective_incoming=len(incoming_identities),
        )
        return 0

    def _reowned_receipt_store_ids(self) -> frozenset[int]:
        """Validate the session-id window's receipt once per ingest attempt."""
        session_id = self._session_id
        if not session_id or self._conversation_id != session_id:
            return frozenset()
        if (cached := getattr(self, "_reowned_receipt_ids", None)) is not None:
            return cached
        self._reowned_receipt_ids = frozenset()
        try:
            ids = self._store.read_metadata_json(reowned_session_rows_key(session_id))
            if not isinstance(ids, list) or not ids or any(type(sid) is not int or sid <= 0 for sid in ids):
                return self._reowned_receipt_ids
            distinct = frozenset(ids)
            if len(distinct) != len(ids):
                return self._reowned_receipt_ids
            count, = self._store.connection.execute(
                "SELECT COUNT(*) FROM json_each(?) j JOIN messages m ON m.store_id = j.value WHERE m.session_id = ?",
                (json.dumps(ids), session_id),
            ).fetchone()
        except ValueError:
            return self._reowned_receipt_ids
        except sqlite3.Error as exc:
            self._raise_ingest_busy(exc)
            return self._reowned_receipt_ids
        if count == len(ids):
            self._reowned_receipt_ids = distinct
        return self._reowned_receipt_ids

    def _cursor_from_reowned_session_rows(
        self, messages, stored_rows, session_count: int, *,
        ingest_drop_decisions: Callable[[], list[bool]] | None = None,
        original_messages: List[Dict[str, Any]] | None = None,
    ) -> tuple[int, dict[int, int]]:
        """Recognize the occurrence-proven prefix of a returning session-id window's raw history."""
        session_id = self._session_id
        if self._conversation_id != session_id or (
            len(stored_rows) == session_count
            and not any(row["conversation_id"] not in ("", session_id) for row in stored_rows)
        ):
            return 0, {}
        reowned = self._reowned_receipt_store_ids()
        if not reowned or len(messages) < len(reowned):
            return 0, {}
        if len(stored_rows) < session_count:
            stored_rows = self._store.get_session_messages(session_id, limit=session_count)
        if not reowned <= {row["store_id"] for row in stored_rows}:
            return 0, {}
        rows = [
            row for row in stored_rows
            if (row["store_id"] in reowned or row["conversation_id"] in ("", session_id))
            and not self._matches_ignore_message_patterns(row, stored_row=True)
        ]
        positions = {row["store_id"]: index for index, row in enumerate(rows)}
        last_receipt_pos = max((positions[sid] for sid in reowned if sid in positions), default=-1)
        if last_receipt_pos < 0:
            return 0, {}
        drops = (ingest_drop_decisions() if ingest_drop_decisions is not None else
                 [self._matches_ignore_message_patterns(message) for message in messages])
        host_messages = messages if original_messages is None else original_messages
        host_uids, uid_bindings, stored_uids, resolved_uids = [], {}, {}, {}
        recognition = uid_recognition_enabled(self)
        if host_message_uid_mode() != "off":
            host_uids = [self._host_occurrence_metadata(message)["message_uid"] for message in host_messages]
            wanted = {uid for uid in host_uids if uid is not None}
            if wanted and (lineage := self._host_uid_lineage_key()[0]) is not None:
                try:
                    uid_bindings = self._store.host_uid_bindings_for(lineage, wanted, ("canonical",))
                    stored_uids = self._store.host_uid_uids_of_stores(lineage, [row["store_id"] for row in rows])
                except sqlite3.Error:
                    logger.debug("LCM could not check UIDs for re-owned session rows", exc_info=True)
                    return 0, {}
                if recognition:
                    resolved_uids = self._host_uid_resolve(
                        [message for message, drop in zip(host_messages, drops) if not drop],
                        identities=[message for message, drop in zip(messages, drops) if not drop],
                        reowned=reowned,
                        defer_tool_segments=True,
                    )
        next_pos, paired_rows, stamp_claimed = 0, {}, set()
        visible = (index for index, drop in enumerate(drops) if not drop)
        for pair, index in enumerate(visible):
            message = messages[index]
            ident = self._message_replay_identity(message, strip_carrier=False, allow_pruned_tool_alias=False)
            if _has_lossy_redacted_identity(ident):
                break
            stamp = _normalize_observed_at(message.get("timestamp"))
            uid = host_uids[index] if host_uids else None
            stamped = rows[next_pos] if stamp is not None and next_pos <= last_receipt_pos else None
            uid_row = resolved_uids.get(pair)
            prior = None
            if uid_row is not None and uid_row["store_id"] in stamp_claimed:
                prior = self._receipt_prior_ingest_row(index, host_messages[index], uid_row["store_id"])
            for row in (stamped, uid_row, prior):
                if row is None:
                    continue
                sid, observed = row["store_id"], row["observed_at"]
                position = positions.get(sid, -1)
                if position < next_pos or (stamp is not None and observed is not None and stamp != observed):
                    continue
                if row is not prior and uid is not None:
                    row_uids = stored_uids.get(sid, ())
                    if (any(bound_id != sid for bound_id, _ in uid_bindings.get(uid, ()))
                            or row_uids and uid not in row_uids):
                        continue
                if row is not uid_row and row is not prior and stamp != observed:
                    continue
                if ident != self._message_replay_identity(
                        row, stored_row=True, strip_carrier=False, allow_pruned_tool_alias=False):
                    continue
                paired_rows[index] = [row]
                next_pos = position + 1
                if uid is None and stamp is not None and sid in reowned:
                    stamp_claimed.add(sid)
                break
            else:
                break
        if paired_rows:
            # Check the combined stamp and UID matches before advancing past
            # the opening assistant of an unproven tool segment.
            hits = set(paired_rows)
            self._identity_anchor_tool_segments(messages, 0, hits, paired_rows)
            stop = min(paired_rows.keys() - hits, default=len(messages))
            paired_rows = {index: rows for index, rows in paired_rows.items() if index < stop}
        pairs = {index: matched[0]["store_id"] for index, matched in paired_rows.items()}
        return max(pairs, default=-1) + 1, pairs

    def _cursor_from_reowned_emission(self, messages, host_messages, tail_rows, session_count) -> int:
        """Replay an own-window emission backed by the receipt and its ordered own continuation."""
        receipt = self._reowned_receipt_store_ids()
        if not receipt:
            return 0
        try:
            proof = self._durable_commit_proof_payload(reowned=True)
            if not proof or proof["version"] != 4 or proof.get("native") or not proof.get("emissions"):
                return 0
            cursor = self._cursor_from_durable_commit_proof(messages, payload=proof, emitted_only=True)
            snapshot = proof.get("output_metadata", ())
            if not cursor or cursor != len(snapshot):
                return 0
            projection, identities = self._occurrence_replay_identities(messages[:cursor], proof, restore_objective=True)
            if not any(entry.generated_span is not None for entry in projection.entries):
                return 0
            ranges = self._coalesce_compression_carry_ranges(proof.get("carry_ranges") or ())
            if (any(session != self._session_id for session, _, _ in ranges)
                    or sum(end - start for _, start, end in ranges) != sum(i is not None for i in identities)):
                return 0
            ids = [sid for _, start, end in ranges for sid in range(start + 1, end + 1)]
            if not receipt.intersection(ids):
                return 0
            rows = self._store.get_batch(ids)
            positions = (i for i, identity in enumerate(identities) if identity is not None)
            for index, sid in zip(positions, ids):
                row = rows.get(sid)
                if (row is None or row["session_id"] != self._session_id
                        or row["conversation_id"] != self._conversation_id and sid not in receipt
                        or identities[index] != self._message_replay_identity(row, stored_row=True)
                        or self._host_occurrence_changed(host_messages[index], snapshot[index])):
                    return 0
            last_emitted = int(proof.get("last_store_id") or 0)
            if not ids or max(ids) > last_emitted or (
                len(tail_rows) < session_count and tail_rows[0]["store_id"] > last_emitted
            ):
                return cursor
            # As in the ordinary own-emission walk, every durable row after the
            # emitted positions must fit. A gateway append is outside this binding.
            continuation = [
                row for row in tail_rows if row["store_id"] > last_emitted
                and row["conversation_id"] == self._conversation_id
            ]
            if len(continuation) > len(messages) - cursor:
                return cursor
            for index, row in enumerate(continuation, cursor):
                occurrence = self._host_occurrence_metadata(host_messages[index])
                identity = self._message_replay_identity(messages[index], strip_carrier=False)
                if (occurrence["message_uid"] is not None
                        or (occurrence["timestamp"] is not None and occurrence["timestamp"] != row["observed_at"])
                        or _has_lossy_redacted_identity(identity)
                        or identity != self._message_replay_identity(row, stored_row=True, strip_carrier=False)):
                    return cursor
            return cursor + len(continuation)
        except Exception as exc:
            self._raise_ingest_busy(exc)
            logger.debug("LCM re-owned emission proof load failed", exc_info=True)
            return 0

    def _reconcile_ingest_cursor_from_store(
        self,
        messages: List[Dict[str, Any]],
        *,
        allow_session_end_replay_proof: bool = False,
        session_counts: Optional[list] = None,
        uid_fetched=None,
        ingest_drop_decisions: Callable[[], list[bool]] | None = None,
        original_messages: List[Dict[str, Any]] | None = None,
        provisional_tool_rewind: set[int] | None = None,
    ) -> int:
        """Infer the in-memory cursor for an existing session after process restart.

        ``session_counts`` (#1286), when given, receives the session's stored row count at this bind.
        """
        self._reowned_receipt_pairs = {}
        if not self._session_id or not messages:
            return 0

        session_count = self._store.get_session_count(self._session_id)
        if session_counts is not None:
            session_counts.append(session_count)
        recognition = uid_recognition_enabled(self)
        uid_cursor = 0
        if recognition:
            receipt_ids = self._reowned_receipt_store_ids()
            bound_uids = set()
            uid_matches = self._host_uid_resolve(
                messages, prefix_only=True, fetched=uid_fetched, bound_uids=bound_uids, reowned=receipt_ids,
            )
            uid_cursor = next((i for i in range(len(messages)) if i not in uid_matches), len(messages))
            if uid_cursor == len(messages):
                return self._record_uid_cursor(messages, uid_cursor, session_count, 0)
        run = _StoreCursorRun(
            messages=messages, session_count=session_count,
            allow_session_end_replay_proof=allow_session_end_replay_proof,
            ingest_drop_decisions=ingest_drop_decisions, original_messages=original_messages,
        )
        if session_count <= 0:
            provisional_cursor = self._cursor_from_provisional_rebind(messages, [], original_messages=original_messages)
            if provisional_cursor is not None and provisional_cursor > uid_cursor:
                self._record_ingest_reconciliation(
                    action="advanced cursor", reason="replayed proven provisional session tail",
                    cursor=provisional_cursor, incoming=len(messages), session_count=0,
                    stored_tail_count=0, effective_incoming=provisional_cursor,
                )
                return provisional_cursor
            uid_prefix = [uid_matches[i] for i in range(uid_cursor)] if uid_cursor else ()
            cursor = self._reconcile_empty_store_session(run, uid_prefix=uid_prefix)
            return self._record_uid_cursor(messages, uid_cursor, session_count, 0) if uid_cursor > cursor else cursor

        tail_limit = min(max(len(messages) * 4, 64), session_count)
        run.tail_limit = tail_limit
        stored_rows = self._store.get_session_tail(self._session_id, limit=tail_limit)
        if not stored_rows:
            return self._record_uid_cursor(messages, uid_cursor, session_count, 0) if uid_cursor else 0
        stored_tail_rows = [
            row
            for row in stored_rows
            if not self._matches_ignore_message_patterns(row, stored_row=True)
        ]
        stored_tail = [
            # #1385: a durable literal placeholder is itself replay evidence.
            # Keep it literal so a newest-two host result can match its own row
            # without borrowing the identity of an older full output.
            self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)
            for row in stored_tail_rows
        ]
        run.stored_tail = stored_tail
        budgeted = bool(uid_cursor)
        if budgeted and (unbound := self._host_uid_unbound_rows(
            messages[uid_cursor:-_UID_ON_CURSOR_CUT_BUDGET], bound_uids
        )):
            logger.info("LCM UID cut budget disabled: unbound_host_rows=%d", unbound)
            budgeted = False
        # Later cuts can mistake new rows for older equal content (#1511). Earlier ones keep their own proof.
        content_cut = (self._host_uid_tail_cut(messages, stored_tail_rows[-1], reowned=receipt_ids)
                       if budgeted and stored_tail_rows else None)
        search = dict(
            stored_tail_rows=stored_tail_rows,
            allow_empty_prefix=True,
            session_count=len(stored_tail),
            raw_session_count=session_count,
            allow_session_end_replay_proof=allow_session_end_replay_proof,
            **({"content_cut": content_cut, "cut_budget": _UID_ON_CURSOR_CUT_BUDGET, "uid_cursor": uid_cursor}
               if budgeted else {}),
        )
        cursor = self._find_reconciled_cursor_for_store_tail(messages, stored_tail, **search)
        # Nothing found but rows of ours in front, in a store from before: search as the version that wrote it did.
        if self._quotes_marks_behind_an_older_proof(messages) and not self._effective_replay_identities(
                messages[:max(cursor or 0, uid_cursor)]):
            token = _QUOTED_MARKS_AS_FILES.set(True)
            try:
                found = self._find_reconciled_cursor_for_store_tail(messages, [
                    self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)
                    for row in stored_tail_rows
                ], **search)
            finally:
                _QUOTED_MARKS_AS_FILES.reset(token)
            cursor = found if (found or 0) > (cursor or 0) else cursor
        head_cursor = self._cursor_from_host_rewrite_head(messages, session_count)
        if head_cursor is not None and head_cursor > (cursor or 0):
            cursor = head_cursor  # the greatest independently proven cursor wins
        proof_cursor = self._cursor_from_durable_commit_proof(messages)
        if proof_cursor is not None and proof_cursor > max(cursor or 0, uid_cursor):
            # The last compaction's durable output proof covers more of this
            # snapshot than content matching could (e.g. it stopped at the
            # scaffold prefix): the proof may extend a cursor, never shrink it.
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason="replayed proven post-compaction continuation",
                cursor=proof_cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=proof_cursor,
            )
            return proof_cursor
        if self._conversation_id != self._session_id:
            tool_rewind = []
            provisional_cursor = self._cursor_from_provisional_rebind(
                messages, stored_tail_rows, original_messages=original_messages, tool_rewind=tool_rewind,
            )
            if provisional_cursor is not None and provisional_cursor > max(cursor or 0, uid_cursor):
                if provisional_tool_rewind is not None:
                    provisional_tool_rewind.update(tool_rewind)
                self._record_ingest_reconciliation(
                    action="advanced cursor", reason="replayed proven provisional session tail",
                    cursor=provisional_cursor, incoming=len(messages), session_count=session_count,
                    stored_tail_count=len(stored_tail), effective_incoming=provisional_cursor,
                )
                return provisional_cursor
        replay_cursor = self._cursor_from_frontier_bound_replay(messages, stored_rows)
        if replay_cursor is not None and replay_cursor > max(cursor or 0, uid_cursor):
            self._record_ingest_reconciliation(
                action="advanced cursor", reason="replayed superseded own-session emission below frontier",
                cursor=replay_cursor, incoming=len(messages), session_count=session_count,
                stored_tail_count=len(stored_tail), effective_incoming=replay_cursor,
            )
            return replay_cursor
        reowned_emission_cursor = (
            self._cursor_from_reowned_emission(
                messages, messages if original_messages is None else original_messages, stored_rows, session_count,
            )
            if max(cursor or 0, uid_cursor) < len(messages) and (
                len(stored_rows) < session_count
                or any(row["conversation_id"] not in ("", self._session_id) for row in stored_rows)
            ) else 0
        )
        if reowned_emission_cursor > max(cursor or 0, uid_cursor):
            self._record_ingest_reconciliation(
                action="advanced cursor", reason="replayed own emission backed by re-owned session rows",
                cursor=reowned_emission_cursor, incoming=len(messages), session_count=session_count,
                stored_tail_count=len(stored_tail), effective_incoming=reowned_emission_cursor,
            )
            return reowned_emission_cursor
        if max(cursor or 0, uid_cursor) < len(messages):
            reowned_cursor, pairs = self._cursor_from_reowned_session_rows(
                messages, stored_rows, session_count, ingest_drop_decisions=ingest_drop_decisions,
                original_messages=original_messages,
            )
            if reowned_cursor > max(cursor or 0, uid_cursor):
                self._reowned_receipt_pairs = pairs
                effective_incoming = (
                    len(messages) - sum(ingest_drop_decisions()) if ingest_drop_decisions is not None
                    else sum(not self._matches_ignore_message_patterns(message) for message in messages)
                )
                self._record_ingest_reconciliation(
                    action="advanced cursor", reason="replayed re-owned session rows",
                    cursor=reowned_cursor, incoming=len(messages), session_count=session_count,
                    stored_tail_count=len(stored_tail), effective_incoming=effective_incoming,
                )
                return reowned_cursor
        lossy_at = next(
            (
                index
                for index, message in enumerate(messages[: cursor or 0])
                if str(message.get("role") or "") != "tool"
                and _has_lossy_redacted_identity(self._message_replay_identity(message))
            ),
            None,
        )
        if lossy_at is not None:
            # A digest-less placeholder makes different rows compare equal, so
            # content equality cannot prove it replayed. Stop the match before
            # the first lossy row: it and the rows after it are stored again
            # (duplicates at worst, never loss; #484 item 11b). Tool rows have
            # their own lossy fence in the matcher (tool-anchored terms).
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason="replayed durable tail up to a lossy redacted row",
                cursor=lossy_at,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(self._effective_replay_identities(messages)),
            )
            return (self._record_uid_cursor(messages, uid_cursor, session_count, len(stored_tail))
                    if uid_cursor > lossy_at else lossy_at)
        if uid_cursor > (cursor or 0):
            return self._record_uid_cursor(messages, uid_cursor, session_count, len(stored_tail))
        if cursor is not None and cursor > 0:
            rewound = False
            # #1511: full literal replay proves position, not a later user occurrence.
            # Keep partial/adopted views and UID-bound occurrences on their existing proofs.
            if (identity_anchor_enabled() and cursor == len(messages) == len(stored_tail_rows)
                    and stored_tail == [self._message_replay_identity(m) for m in messages]):
                stamps = [_normalize_observed_at(m.get("timestamp")) for m in messages]
                changed = [i for i, (stamp, row) in enumerate(zip(stamps, stored_tail_rows))
                           if stamp is not None and row.get("observed_at") is not None
                           and stamp != row["observed_at"]]
                rewind = changed[0] if len(changed) == 1 else cursor
                if (rewind < cursor and proof_cursor is None and not self._active_emission_proof()
                        and messages[rewind].get("role") == "user" and not messages[rewind].get("message_uid")
                        and stamps[rewind] > stored_tail_rows[rewind]["observed_at"]
                        and all(stamps[i] is not None and stamps[i] == stored_tail_rows[i].get("observed_at")
                                for i in range(rewind + 1, len(messages)))):
                    # A durable stamp witness explains the row even beyond its recorded stamp.
                    explained = {rel["store_id"] for kind in ("carried_stamp", "alt_stamp")
                                 for rel in self._store.get_message_relations(
                                     [stored_tail_rows[rewind]["store_id"]], kind)}
                    bound = {}
                    if host_message_uid_mode() != "off" and self._store._host_uid_table_exists():
                        lineage, _problem = self._host_uid_lineage_key()
                        bound = self._store.host_uid_uids_of_stores(
                            lineage, [stored_tail_rows[rewind]["store_id"]], ("canonical",)
                        ) if lineage is not None else {r["store_id"]: True for r in stored_tail_rows}
                    if stored_tail_rows[rewind]["store_id"] not in explained and not bound.get(stored_tail_rows[rewind]["store_id"]):
                        cursor = rewind
                        rewound = True
            reason = (
                "replayed durable tail before a later user occurrence" if rewound else
                "skipped scaffold-only prefix"
                if not self._effective_replay_identities(messages[:cursor])
                else "replayed durable tail"
            )
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason=reason,
                cursor=cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(self._effective_replay_identities(messages)),
            )
            logger.debug(
                "LCM reconciled ingest cursor after existing-session bind: session=%s cursor=%d incoming=%d stored_tail=%d session_count=%d reason=%s",
                self._session_id,
                cursor,
                len(messages),
                len(stored_tail),
                session_count,
                reason,
            )
            return cursor

        return self._reconcile_unmatched_store_history(run)

    def _provisional_rebind_proof(self, provisional_owners, names=()):
        session_id = self._session_id
        current_binding = self._emission_binding()
        for owner in provisional_owners:
            previous = self._lifecycle.get_by_conversation(owner)
            if previous is None or not (
                previous.current_session_id == session_id
                or previous.current_session_id is None and previous.last_finalized_session_id == session_id
                or owner in names  # #1250: after a crash the old route names the next chat; the proof is this session's
            ):
                continue
            proof = self._durable_commit_proof_payload(binding={
                **current_binding, "conversation_id": owner, "reset_epoch": previous.last_reset_at,
            })
            if proof and proof["version"] == 4 and not proof.get("native") and (
                current_binding["reset_epoch"] is None
                or float(proof.get("created_at") or 0) > current_binding["reset_epoch"]
            ):
                return proof
        return None

    def _is_ignored_without_row(self, message, row) -> bool:
        """#1250: whether ``message`` is ignored, or our placeholder for an ignored one, and ``row`` is not a copy of it.
        The ordered walks pass over it, because an ignored message is never stored."""
        text = text_content_for_pattern_matching(message.get("content")) or ""
        return bool(_IGNORED_REPLAY_PLACEHOLDER_RE.fullmatch(text.strip())
                    or self._matches_ignore_message_patterns(message)) and (
            not row or self._message_replay_identity(message, strip_carrier=False)
            != self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False))

    def _cursor_from_provisional_rebind(
        self, messages, stored_rows, *, original_messages=None, tool_rewind=None,
    ) -> Optional[int]:
        """Use the old provisional binding's emitted head and ordered rows to prove replay."""
        session_id = self._session_id
        if not self._conversation_id or self._conversation_id == session_id:
            return None
        try:
            predecessors = self._rotation_predecessor_session_ids(session_id)
            owners = {session_id, *predecessors}
            if self._conversation_id in owners:
                return None
            # #1250: after /handoff the previous binding is another proven name of this session.
            names = []
            if any(row["conversation_id"] not in {"", self._conversation_id, *owners} for row in stored_rows):
                names = session_route_names(self._store.connection, self._conversation_id, session_id)
            owners.update(names)
            stored_rows = [
                row for row in stored_rows
                if not (row["conversation_id"] in owners and row["source"] == _DELEGATE_SOURCE)
            ]
            if not predecessors and not any(row["conversation_id"] in owners for row in stored_rows):
                return None
            proof = self._provisional_rebind_proof([session_id, *predecessors, *names], names)
            if not proof:
                return None
            cursor = self._cursor_from_durable_commit_proof(messages, payload=proof, provisional_owners=owners)
            if not cursor:
                return None
            # The normal matcher falls back to a scaffold-only prefix without S's descriptors.
            # The emitted head must bind as a scaffold or a carrier backed by a store id.
            # Every projected raw occurrence must still match its row in the ordered tail.
            projection, identities = self._occurrence_replay_identities(messages, proof)
            matched = [(index, identity) for index, identity in enumerate(identities[:cursor]) if identity is not None]
            # What stands in the list without our own text: behind a carrier's summary only the host's message.
            own = [message if entry.generated_span is None else {**message, "content": entry.effective_identity[1].strip()}
                   for message, entry in zip(messages, projection.entries[:cursor])]
            if not matched or not any(
                entry.generated_span is not None and (
                    identity is None or entry.kind == "carrier" and (
                        (entry.retained_source or {}).get("store_id") or self._is_ignored_without_row(message, None))
                )
                for message, entry, identity in zip(own, projection.entries, identities)
            ):
                return None
            if proof["conversation_id"] in predecessors:
                carried = {}
                for source, start, end in self._coalesce_compression_carry_ranges(proof.get("carry_ranges") or ()):
                    if source not in predecessors:
                        continue
                    page = self._store.get_range(source, start + 1, end, limit=len(matched) + 1)
                    if len(page) > len(matched):
                        return None
                    carried.update(
                        (row["store_id"], row) for row in page
                        if row["conversation_id"] in owners and row["source"] != _DELEGATE_SOURCE
                    )
                stored_rows = sorted([*stored_rows, *carried.values()], key=lambda row: row["store_id"])
            shown, left = [], list(stored_rows)
            for index, identity in reversed(matched):
                if self._is_ignored_without_row(own[index], left[-1] if left else None):
                    continue
                if not left:
                    return None
                shown.append((index, identity, left.pop()))
            matched, suffix = [(index, identity) for index, identity, _ in shown[::-1]], [row for *_, row in shown[::-1]]
            if not any(row["conversation_id"] in owners for row in suffix):
                return None
            metadata = self._remapped_output_metadata(messages, proof, cursor)
            # The emission proves its own positions. Later rows need an independent
            # witness: the provisional proof only matched their content and order.
            last_store_id = int(proof.get("last_store_id") or 0)
            tail = {
                index: row for (index, _), row in zip(matched, suffix)
                if index not in metadata and row["store_id"] > last_store_id
            }
            host_messages = messages if original_messages is None else original_messages
            occurrences = {index: self._host_occurrence_metadata(host_messages[index]) for index in tail}
            bindings, row_uids, resolved_uids = {}, {}, {}
            if tail and host_message_uid_mode() != "off":
                wanted = {item["message_uid"] for item in occurrences.values()} - {None}
                if wanted and (lineage := self._host_uid_lineage_key()[0]) is not None:
                    tail_ids = {row["store_id"] for row in tail.values()}
                    bindings = self._store.host_uid_bindings_for(lineage, wanted, ("canonical",))
                    row_uids = self._store.host_uid_uids_of_stores(lineage, tail_ids)
                    if uid_recognition_enabled(self):
                        tail_indexes = list(tail)
                        resolved = self._host_uid_resolve(
                            [host_messages[index] for index in tail_indexes],
                            [messages[index] for index in tail_indexes],
                            reowned=tail_ids,
                        )
                        resolved_uids = {tail_indexes[i]: row for i, row in resolved.items()}
            for (index, identity), row in zip(matched, suffix):
                retained_id = (projection.entries[index].retained_source or {}).get("store_id")
                if row["conversation_id"] not in {"", self._conversation_id, *owners} or (
                    (retained_id is not None and retained_id != row["store_id"])
                    or _has_lossy_redacted_identity(identity)
                    or identity != self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)
                    or (index not in tail and self._host_occurrence_changed(
                        messages[index], metadata.get(index, {"timestamp": row["observed_at"]})
                    ))
                ):
                    return None
                if index in tail:
                    stamp, uid = occurrences[index]["timestamp"], occurrences[index]["message_uid"]
                    observed = row["observed_at"]
                    store_id = row["store_id"]
                    durable_uids = row_uids.get(store_id, ())
                    uid_conflict = uid is not None and (
                        any(bound != store_id for bound, _ in bindings.get(uid, ()))
                        or durable_uids and uid not in durable_uids
                    )
                    uid_row = resolved_uids.get(index)
                    # #1250: after a move the id bound to this very row is a witness too, next to bytes and order.
                    same_uid = (uid_row is not None and uid_row["store_id"] == store_id
                                or names and uid is not None and uid in durable_uids)
                    same_stamp = stamp is not None and stamp == observed
                    if (uid_conflict or (stamp is not None and observed is not None and not same_stamp)
                            or not (same_stamp or same_uid)):
                        cursor = index
                        break
            hits = set(range(cursor))
            matched_rows = {index: [row] for (index, _), row in zip(matched, suffix) if index < cursor}
            self._identity_anchor_tool_segments(messages, 0, hits, matched_rows, proven=range(min(tail, default=cursor)))
            cut = min((index for index in range(cursor) if index not in hits), default=cursor)
            if tool_rewind is not None and cut < cursor:
                end = cut + 1
                while end < len(messages) and messages[end].get("role") == "tool":
                    end += 1
                tool_rewind.extend(range(cut, end))
            return cut
        except Exception:
            logger.debug("LCM provisional rebind proof load failed", exc_info=True)
            return None

    @staticmethod
    def _missing_tool_name_matches(rows, index, call_id, name):
        """Resolve a nameless result from its own contiguous assistant/tool group."""
        row = rows[index]
        if row.get("tool_name") or row.get("name") or row.get("tool_call_id") != call_id:
            return False
        owner = index - 1
        while owner >= 0 and rows[owner].get("role") == "tool":
            owner -= 1
        if owner < 0 or rows[owner].get("role") != "assistant":
            return False
        calls = rows[owner].get("tool_calls")
        if not isinstance(calls, list):
            return False
        matches = [call.get("function") for call in calls if isinstance(call, dict) and call.get("id") == call_id]
        return len(matches) == 1 and isinstance(matches[0], dict) and matches[0].get("name") == name

    def _matches_session_with_missing_tool_names(self, messages, incoming_identities, rows, stored_identities):
        """Add a name-only fallback to the position-bound cold replay comparison."""
        resolved = False
        for index, (message, incoming, row, stored) in enumerate(zip(messages, incoming_identities, rows, stored_identities)):
            if _has_lossy_redacted_identity(incoming):
                return False
            stamp = _normalize_observed_at(message.get("timestamp"))
            if stamp is not None and row.get("observed_at") is not None and stamp != row["observed_at"]:
                return False
            if incoming == stored:
                continue
            role, content, call_id, _, name = incoming
            if (role != "tool" or not call_id or incoming[:4] != stored[:4] or bool(name) == bool(stored[4])
                    or content == _HERMES_PRUNED_TOOL_PLACEHOLDER
                    or content != (normalize_content_value(message.get("content")) or "")
                    or content != (normalize_content_value(row.get("content")) or "")):
                return False
            explicit = message if name else row
            if str(explicit.get("tool_name") or explicit.get("name") or "") != (name or stored[4]):
                return False
            if not self._missing_tool_name_matches(rows if name else messages, index, call_id, name or stored[4]):
                return False
            resolved = True
        return resolved

    def _record_uid_cursor(self, messages, cursor, session_count, stored_tail_count):
        self._record_ingest_reconciliation(
            action="advanced cursor", reason="replayed UID-bound prefix", cursor=cursor,
            incoming=len(messages), session_count=session_count, stored_tail_count=stored_tail_count,
            effective_incoming=cursor)
        return cursor

    def _replayed_tool_segment_indexes_after_cursor(
        self,
        messages: List[Dict[str, Any]],
        cursor: int,
        *, consumed_store_ids=(), consumed_pairs=None,
    ) -> set[int]:
        """Find exact durable tool pairs replayed after a preserved new delta.

        This runs on the residual messages once ``_reconcile_ingest_cursor_``
        ``from_store`` has advanced over an earlier durable prefix, and it
        matches durable identities on its own -- it never consults that
        function's guards. So it carries its own copy of the lossy-redaction
        rule: redacted-normalized equality is NOT identity for replay proof.
        Without it, a fresh same-id result of ``password=ghijkl`` matches the
        stored placeholder of ``password=abcdef`` and this helper removes both
        the new invocation and its issuing assistant. Excluded at both ends --
        the durable set and the candidate rows -- so neither side can supply
        the collapsed half of a match. Pinned by ``test_lossy_redacted_pair_``
        ``after_reconciled_prefix_is_persisted_not_replayed``.

        The durable side is a MULTISET, not a set, and every marked segment
        CONSUMES the identities it matched. A reused ``tool_call_id`` is
        permitted (see ``stored_tool_identities``), so N identical candidate
        invocations -- a side-effecting tool called twice, both returning "ok"
        -- are not all proven by the K<N copies the store actually holds. Set
        membership dropped every copy; the counter drops exactly K and lets the
        surplus persist (#259: visible duplication beats silent loss; the #203
        out-of-band fix bounds the same way). Consumption is atomic per
        segment: the assistant and all of its matched results are debited
        together, and a segment that cannot fully cover its needs debits
        nothing. Pinned by ``test_repeated_identical_tool_invocation_is_``
        ``persisted_not_replayed``.

        #2172: reserve copies shown in the host's own prefix before stored
        copies can prove replay after the cursor, so every suppression is
        backed by a stored copy the host prefix does not account for.
        Over-reserving can keep a duplicate. Copies compacted out of the host
        view are not reserved; that known case is planned for v0.30.0.

        #2151: ``consumed_pairs`` maps host prefix indexes to the stored rows the
        ingest record proved for them. Each such row is held back once: by its
        stored copy when the tail holds it, otherwise by its host copy.

        #1385: a Hermes salvage placeholder that took a stored row's identity
        matches by construction, not by occurrence. It cannot prove segment
        replay: a fresh same-id call can genuinely return the placeholder text.
        Prefer a duplicate ambiguous salvage pair over losing a fresh pair.
        #1540 exception: a borrowed pair bound to a unique stamped user occurrence,
        with proven UIDs, can be suppressed.
        """
        if not self._session_id or cursor >= len(messages):
            return set()
        session_count = self._store.get_session_count(self._session_id)
        if session_count <= 0:
            return set()
        tail_limit = min(max(len(messages) * 4, 64), session_count)
        tail_rows = self._store.get_session_tail(self._session_id, limit=tail_limit)
        consumed_pairs = consumed_pairs or {}
        consumed = set(consumed_store_ids) | set(consumed_pairs.values())
        stored_rows = [row for row in tail_rows if row["store_id"] not in consumed]
        stored_identity_counts = Counter(
            identity
            for identity in (
                self._message_replay_identity(row, stored_row=True)
                for row in stored_rows
                if not self._matches_ignore_message_patterns(row, stored_row=True)
            )
            if not _has_lossy_redacted_identity(identity)
        )
        # #2151 x #2185: a ledger pair whose counted stored copy just left these
        # counts is already held back once. Subtracting its host copy as well held
        # it back twice, so an exact replay after the cursor was stored again. A
        # pair whose stored copy is outside the tail, uncounted, or reads
        # differently keeps its host reservation below.
        tail_by_id = {row["store_id"]: row for row in tail_rows}
        held = {
            idx for idx, store_id in consumed_pairs.items()
            if idx < cursor and store_id in tail_by_id
            and not self._matches_ignore_message_patterns(tail_by_id[store_id], stored_row=True)
            and self._message_replay_identity(tail_by_id[store_id], stored_row=True)
            == self._message_replay_identity(messages[idx])
        }
        prefix_counts = Counter(
            identity
            for identity in (
                self._message_replay_identity(row)
                for idx, row in enumerate(messages[:max(0, cursor)])
                if idx not in held
                and str(row.get("role") or "") in {"assistant", "tool"}
                and not self._matches_ignore_message_patterns(row)
            )
            if not _has_lossy_redacted_identity(identity)
        )
        # Only assistant/tool identities can match the segment scan. Subtract their
        # WHOLE prefix, less the held pairs, even when the stored tail covers less:
        # each suppression is then backed by a stored copy the prefix does not
        # account for. Over-reserving can keep a duplicate.
        stored_identity_counts.subtract(prefix_counts)
        # Review round 4: a stored result proves a replay only for a stored copy of the call it follows. Count each
        # stored result under the call that owns it, and reserve the host prefix's own pairs the same way.
        owned = Counter()
        for rows, stored_side, skip in ((tail_rows, True, consumed), (messages[:max(0, cursor)], False, held)):
            owner = None
            for pos, row in enumerate(rows):
                role = str(row.get("role") or "")
                if role != "tool":
                    owner = (self._message_replay_identity(row, stored_row=stored_side)
                             if role == "assistant" and row.get("tool_calls") else None)
                    continue
                key = row["store_id"] if stored_side else pos
                if (owner is None or key in skip
                        or self._matches_ignore_message_patterns(row, stored_row=stored_side)):
                    continue
                identity = self._message_replay_identity(row, stored_row=stored_side)
                if not _has_lossy_redacted_identity(identity):
                    owned[(owner, identity)] += 1 if stored_side else -1
        replayed: set[int] = set()
        metadata = None  # Loaded once, only when a borrowed pair binds.
        users = None  # Lazily index both views once per replay scan.
        protected = set()
        stored_uids: set[str] = set()
        at_cursor = self._replayed_results_at_cursor(
            messages, cursor, tail_rows, consumed, consumed_pairs, stored_identity_counts)
        for idx in at_cursor:
            owned[(self._message_replay_identity(messages[cursor - 1]), self._message_replay_identity(messages[idx]))] -= 1
        replayed.update(at_cursor)
        index = max(0, cursor)
        while index < len(messages):
            assistant = messages[index]
            if str(assistant.get("role") or "") != "assistant" or not assistant.get("tool_calls"):
                index += 1
                continue
            assistant_identity = self._message_replay_identity(assistant)
            if _has_lossy_redacted_identity(assistant_identity):
                index += 1
                continue
            call_ids = {
                str(call.get("id") or "")
                for call in assistant.get("tool_calls") or []
                if isinstance(call, dict) and str(call.get("id") or "")
            }
            bound_replays: set[int] = set()
            result_indexes: dict[str, int] = {}
            # What this segment would consume from the durable multiset: its
            # assistant plus one occurrence per matched result.
            segment_needs: Counter[tuple[str, str, str, str, str]] = Counter()
            segment_needs[assistant_identity] += 1
            probe = index + 1
            while probe < len(messages) and str(messages[probe].get("role") or "") == "tool":
                result = messages[probe]
                tool_call_id = str(result.get("tool_call_id") or "")
                content = normalize_content_value(result.get("content")) or ""
                result_identity = self._message_replay_identity(result)
                borrows = (content == _HERMES_PRUNED_TOOL_PLACEHOLDER
                           and result_identity[1] != _HERMES_PRUNED_TOOL_PLACEHOLDER)
                if borrows and users is None:
                    users = ({}, {})
                    for rows, stored, positions in ((tail_rows, True, users[0]), (messages, False, users[1])):
                        for pos, row in enumerate(rows):
                            if str(row.get("role") or "") == "user":
                                key = (_normalize_observed_at(row.get("observed_at" if stored else "timestamp")),
                                       self._message_replay_identity(row, stored_row=stored, allow_pruned_tool_alias=False))
                                positions.setdefault(key, []).append(pos)
                    protected = _hermes_salvage_protected_positions(messages)
                if borrows and self._bound_retry_placeholder_replay(messages, index, probe, tail_rows, users, protected):
                    if metadata is None:
                        try:
                            proof = self._durable_commit_proof_payload()
                            metadata = self._remapped_output_metadata(messages, proof, len(messages)) if proof else False
                            # A prefix edit can end the forward remap before this
                            # occurrence. Resolve its UID by membership, not position.
                            stored_uids = {row["message_uid"] for row in (proof or {}).get("output_metadata", ())
                                           if row.get("message_uid")}
                        except Exception:
                            logger.debug("LCM replayed tool-segment proof load failed", exc_info=True)
                            metadata = False  # Unprovable: borrowed pairs stay unbound (base behaviour).
                    user_uid = self._host_occurrence_metadata(messages[index - 1])["message_uid"]
                    stored_uid = (metadata or {}).get(index - 1, {}).get("message_uid")
                    # Pair UIDs, when known, outrank the user's: the row-level check below governs them.
                    pair_uid = any(self._host_occurrence_metadata(messages[i])["message_uid"] for i in (index, probe))
                    new_user_uid = metadata is not False and user_uid and (
                        user_uid != stored_uid if stored_uid is not None else (
                            index - 1 < len((proof or {}).get("output_metadata", ()))
                            and user_uid not in stored_uids
                        )
                    )
                    if metadata is not False and not (new_user_uid and not pair_uid):
                        bound_replays.update((index, probe))
                if (
                    tool_call_id in call_ids
                    and not _is_hermes_persisted_output_marker(content)
                    and not _has_lossy_redacted_identity(result_identity)
                    and result_identity in stored_identity_counts
                    and (not borrows or probe in bound_replays)
                ):
                    result_indexes[tool_call_id] = probe
                    segment_needs[result_identity] += 1
                probe += 1
            pair_needs = Counter((assistant_identity, self._message_replay_identity(messages[idx]))
                                 for idx in result_indexes.values())
            if (
                call_ids
                and call_ids.issubset(result_indexes)
                and (not bound_replays or all(
                    (uid := self._host_occurrence_metadata(messages[idx])["message_uid"]) is None
                    or uid == ((metadata or {}).get(idx, {}).get("message_uid")
                               or (uid if uid in stored_uids else None))
                    for idx in (index, *result_indexes.values())
                ))
                and all(
                    stored_identity_counts[identity] >= needed
                    for identity, needed in segment_needs.items()
                )
                and all(owned[pair] >= needed for pair, needed in pair_needs.items())
            ):
                stored_identity_counts.subtract(segment_needs)
                owned.subtract(pair_needs)
                replayed.add(index)
                replayed.update(result_indexes.values())
            index = max(index + 1, probe)
        return replayed

    def _replayed_results_at_cursor(self, messages, cursor, tail_rows, consumed, consumed_pairs, counts) -> set[int]:
        """#2163: tool results at the cursor whose call is the last row of the proven prefix.

        The segment scan starts at an assistant row, so these results never join a group. One is a
        replay only on occurrence evidence, never on a matching identity alone (hosts reuse
        ``tool_call_id``, #2172). The stored copy of the call is the row the ledger bound to it (a
        binding outside the tail proves nothing); without a binding it is the call's only copy in the
        tail, and its ids must sit on exactly one assistant row on each side, so no other occurrence
        of the call can be the one replayed. That copy must be followed directly by a stored result
        with the same literal identity (a borrowed placeholder alias is not evidence, #1385), unspent
        by the prefix, and the multiset must still hold a copy, which is then spent. A host and stored
        stamp that differ, on the call or on the result, veto the match. Anything unproven is stored.
        The stored results that follow the located call copy belong to that occurrence: each one this
        helper does not spend is reserved from ``counts``, so it can never prove a later call's result
        after the cursor (a reused id with other arguments, review round 3). Over-reserving can keep a
        duplicate; it never drops a row.
        """
        call_index = cursor - 1
        if call_index < 0 or str(messages[call_index].get("role") or "") != "assistant":
            return set()
        call_ids = {str(call.get("id") or "") for call in messages[call_index].get("tool_calls") or []
                    if isinstance(call, dict) and str(call.get("id") or "")}
        call_identity = self._message_replay_identity(messages[call_index])
        if not call_ids or _has_lossy_redacted_identity(call_identity):
            return set()
        position = {row["store_id"]: pos for pos, row in enumerate(tail_rows)}

        def carriers(rows):
            return sum(str(row.get("role") or "") == "assistant" and any(
                isinstance(call, dict) and str(call.get("id") or "") in call_ids
                for call in row.get("tool_calls") or []) for row in rows)
        if call_index in consumed_pairs:
            at = position.get(consumed_pairs[call_index])
        else:
            copies = [pos for pos, row in enumerate(tail_rows)
                      if self._message_replay_identity(row, stored_row=True) == call_identity]
            unique = len(copies) == 1 and carriers(tail_rows) == 1 and carriers(messages) == 1
            at = copies[0] if unique else None
        if at is None or self._message_replay_identity(tail_rows[at], stored_row=True) != call_identity:
            return set()
        following = []
        for row in tail_rows[at + 1:]:
            if str(row.get("role") or "") != "tool":
                break
            following.append(row)
        spent: set[int] = set()

        def reserve_unspent():
            for row in following:
                if (row["store_id"] in spent or row["store_id"] in consumed
                        or self._matches_ignore_message_patterns(row, stored_row=True)):
                    continue
                identity = self._message_replay_identity(row, stored_row=True)
                if counts[identity] > 0:
                    counts[identity] -= 1
        call_stamp = self._host_occurrence_metadata(messages[call_index])["timestamp"]
        stored_call_stamp = _normalize_observed_at(tail_rows[at].get("observed_at"))
        if call_stamp is not None and stored_call_stamp is not None and call_stamp != stored_call_stamp:
            reserve_unspent()
            return set()  # a different occurrence of the same call
        stored_results = {}
        for row in following:
            stored_results.setdefault(str(row.get("tool_call_id") or ""), row)
        replayed, index = set(), cursor
        while index < len(messages) and str(messages[index].get("role") or "") == "tool":
            result = messages[index]
            tool_call_id = str(result.get("tool_call_id") or "")
            identity = self._message_replay_identity(result)
            literal = self._message_replay_identity(result, allow_pruned_tool_alias=False)
            stored = stored_results.pop(tool_call_id, None) if tool_call_id in call_ids else None
            host_stamp = self._host_occurrence_metadata(result)["timestamp"]
            stored_stamp = _normalize_observed_at(stored.get("observed_at")) if stored else None
            if (stored is not None and stored["store_id"] not in consumed
                    and not self._matches_ignore_message_patterns(stored, stored_row=True)
                    and not _is_hermes_persisted_output_marker(normalize_content_value(result.get("content")) or "")
                    and not _has_lossy_redacted_identity(identity)
                    and self._message_replay_identity(stored, stored_row=True, allow_pruned_tool_alias=False) == literal
                    and (host_stamp is None or stored_stamp is None or host_stamp == stored_stamp)
                    and counts[identity] > 0):
                counts[identity] -= 1
                spent.add(stored["store_id"])
                replayed.add(index)
            index += 1
        reserve_unspent()
        return replayed

    def _bound_retry_placeholder_replay(self, messages, call_index, result_index, stored_rows, users, protected) -> bool:
        """Bind a borrowed pair to the durable occurrence of its stamped user."""
        if not identity_anchor_enabled():
            return False
        user_index = call_index - 1
        if user_index < 0 or str(messages[user_index].get("role") or "") != "user":
            return False
        stamp = _normalize_observed_at(messages[user_index].get("timestamp"))
        if stamp is None:
            return False  # Unknown metadata is not proof of replay (nor a conflict).
        user_identity = self._message_replay_identity(messages[user_index], allow_pruned_tool_alias=False)
        call_identity = self._message_replay_identity(messages[call_index], allow_pruned_tool_alias=False)
        result_literal = self._message_replay_identity(messages[result_index], allow_pruned_tool_alias=False)
        result_id = str(messages[result_index].get("tool_call_id") or "")
        protected = result_index in protected
        matches = [(j, stored_rows[j]) for j in users[0].get((stamp, user_identity), ())]
        if len(matches) != 1:
            return False  # An ambiguous or absent stored occurrence cannot prove replay.
        # The stored side is a tail window; host duplicates may be fresh occurrences.
        if len(users[1].get((stamp, user_identity), ())) != 1:
            return False
        for j, row in matches:
            if not (str(row.get("role") or "") == "user" and j + 2 < len(stored_rows)
                    and _normalize_observed_at(row.get("observed_at")) == stamp
                    and self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False) == user_identity):
                continue
            stored_call, stored_result = stored_rows[j + 1], stored_rows[j + 2]
            if any(
                stamp is not None and stored_stamp is not None and stamp != stored_stamp
                for host, stored in ((messages[call_index], stored_call), (messages[result_index], stored_result))
                for stamp, stored_stamp in ((self._host_occurrence_metadata(host)["timestamp"],
                                             _normalize_observed_at(stored.get("observed_at"))),)
            ):
                continue
            if self._message_replay_identity(stored_call, stored_row=True, allow_pruned_tool_alias=False) != call_identity:
                continue
            stored_literal = self._message_replay_identity(stored_result, stored_row=True, allow_pruned_tool_alias=False)
            stored_text = str(stored_result.get("content") or "")
            if stored_literal == result_literal or (
                    not protected and str(stored_result.get("role") or "") == "tool"
                    and str(stored_result.get("tool_call_id") or "") == result_id
                    and len(stored_text) > _HERMES_PRUNE_MIN_CHARS and not _is_stored_nonstring_content(stored_text)):
                return True
        return False

    def _raw_externalized_placeholder_replay_identity(self, msg: Dict[str, Any]) -> tuple[str, str, str, str]:
        return (
            str(msg.get("role") or "unknown"),
            normalize_content_value(msg.get("content")) or "",
            self._stable_tool_calls_identity(msg.get("tool_calls")),
            str(msg.get("tool_call_id") or ""),
        )

    def _replay_identity_sha256(
        self,
        message: Dict[str, Any],
        *,
        stored_row: bool = False,
    ) -> str:
        identity = self._message_replay_identity(
            message,
            stored_row=stored_row,
        )
        serialized = json.dumps(
            list(identity),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _folded_tail_lineage_metadata_key(self) -> str:
        return self._replay_snapshot_metadata_key("folded_tail_lineage")

    def _exact_session_store_row(
        self,
        store_id: int,
    ) -> Optional[Dict[str, Any]]:
        if not self._session_id or store_id <= 0:
            return None
        rows = self._store.load_session_page(
            self._session_id,
            after_store_id=store_id - 1,
            limit=1,
        )
        if not rows or int(rows[0].get("store_id") or 0) != store_id:
            return None
        return rows[0]

    def _write_folded_tail_lineage(
        self,
        folded_message: Dict[str, Any],
        source_store_id: int,
    ) -> bool:
        """Persist exact occurrence proof for one generated-context fold."""
        if not self._session_id:
            return False
        try:
            source_row = self._exact_session_store_row(int(source_store_id))
            if source_row is None:
                return False
            folded_identity = self._message_replay_identity(folded_message)
            source_identity = self._message_replay_identity(
                source_row,
                stored_row=True,
            )
            if (
                folded_identity[0] != source_identity[0]
                or folded_identity[2:] != source_identity[2:]
            ):
                return False
            payload = {
                "version": 1,
                "folded_identity_sha256": self._replay_identity_sha256(
                    folded_message
                ),
                "source_store_id": int(source_store_id),
                "source_identity_sha256": self._replay_identity_sha256(
                    source_row,
                    stored_row=True,
                ),
            }
            self._write_compaction_metadata(
                self._folded_tail_lineage_metadata_key(),
                json.dumps(payload, sort_keys=True),
                skip_unchanged=True,
            )
        except Exception:
            logger.debug("LCM folded-tail lineage metadata write failed", exc_info=True)
            return False
        return True

    def _clear_folded_tail_lineage(self) -> bool:
        if not self._session_id:
            return False
        try:
            self._write_compaction_metadata(
                self._folded_tail_lineage_metadata_key(),
                json.dumps({"version": 1, "source_store_id": 0}, sort_keys=True),
                skip_unchanged=True,
            )
        except Exception:
            logger.debug("LCM folded-tail lineage metadata clear failed", exc_info=True)
            return False
        return True

    def _load_folded_tail_lineage(
        self,
        messages: List[Dict[str, Any]],
    ) -> Optional[tuple[Dict[str, Any], Dict[str, Any]]]:
        """Resolve one exact folded active occurrence to its durable source row."""
        if not self._session_id:
            return None
        try:
            key = self._folded_tail_lineage_metadata_key()
            cache = getattr(self._store, "_ingest_folded_tail_reads", None)
            if cache is not None and key in cache:
                payload = cache[key]
            else:
                payload = self._store.read_metadata_json(key)
                if cache is not None:
                    cache[key] = payload
            if not isinstance(payload, dict) or payload.get("version") != 1:
                return None
            source_store_id = int(payload.get("source_store_id") or 0)
            folded_digest = str(payload.get("folded_identity_sha256") or "")
            source_digest = str(payload.get("source_identity_sha256") or "")
            if source_store_id <= 0 or not folded_digest or not source_digest:
                return None
            source_row = self._exact_session_store_row(source_store_id)
            if (
                source_row is None
                or self._replay_identity_sha256(source_row, stored_row=True)
                != source_digest
            ):
                return None
            matches = [
                message
                for message in messages
                if self._replay_identity_sha256(message) == folded_digest
            ]
            if len(matches) != 1:
                return None
            folded_identity = self._message_replay_identity(matches[0])
            source_identity = self._message_replay_identity(
                source_row,
                stored_row=True,
            )
            if (
                folded_identity[0] != source_identity[0]
                or folded_identity[2:] != source_identity[2:]
            ):
                return None
            return matches[0], source_row
        except Exception:
            logger.debug("LCM folded-tail lineage metadata load failed", exc_info=True)
            return None

    def _active_folded_tail_identity_overrides(
        self,
        messages: List[Dict[str, Any]],
    ) -> dict[int, tuple[str, str, str, str, str]]:
        """Return exact active-to-source identity overrides for one durable fold."""
        folded_lineage = self._load_folded_tail_lineage(messages)
        if folded_lineage is None:
            return {}
        folded_message, source_row = folded_lineage
        return {
            id(folded_message): self._message_replay_identity(
                source_row,
                stored_row=True,
            )
        }

    def _is_registered_folded_tail_message(
        self,
        message: Dict[str, Any],
    ) -> bool:
        """Return whether ``message`` is the unique active durable fold."""
        return bool(self._active_folded_tail_identity_overrides([message]))

    def _get_store_id_map_for_messages(
        self, messages: List[Dict[str, Any]], occurrences=None, *, exclude_store_ids=frozenset(), uid_first=True,
        head_in_order=False, late_messages=frozenset(),
    ) -> dict[int, int]:
        """Map current raw message objects back to store_ids in stable order.

        Matching starts strictly after ``_last_compacted_store_id`` so repeated
        content from older already-compacted history cannot hijack the mapping.
        Synthetic summary messages simply fail to match and are skipped.  When
        active context has more occurrences of an identical replay identity than
        the store has, the surplus earliest active occurrences are treated as
        synthetic/carry-over and left unmapped so they cannot steal later stored
        literal copies with the same content.

        One explicitly registered retained-user occurrence may sit at or below
        the compaction frontier. It is admitted only when exactly one active
        message has its durable identity, so content duplication cannot make the
        old row hijack another occurrence.

        ``head_in_order`` (#3548): the text behind our own summary at the top stands before every later message, so
        it does not take a stored row that lies behind one of theirs (a copy, or a head that was stored again).
        ``late_messages`` (#1162), by id(), take no stored row either; they still count among the messages equal to them.
        """
        # #4135: keep the occurrence ingest chose, even on a slice. Match only the other rows as usual.
        spans = client_spans(self)
        if spans and any(id(m) in spans for m in messages):
            rest = [i for i, m in enumerate(messages) if id(m) not in spans]
            reserved = {sid for parts in spans.values() for sid in parts}
            found = self._get_store_id_map_for_messages(
                [messages[i] for i in rest], [occurrences[i] for i in rest] if occurrences else None,
                exclude_store_ids=reserved.union(exclude_store_ids), uid_first=uid_first,  # a caller can pass a dict
                head_in_order=head_in_order, late_messages=late_messages) if rest else {}
            frontier = self._store_complete_frontier()
            found.update((id(m), span[-1]) for m in messages if (span := spans.get(id(m)))
                         and span[-1] > frontier and span[-1] not in exclude_store_ids and id(m) not in late_messages)
            return found
        candidates: list[Dict[str, Any]] = []
        head = self._leading_carrier_index(messages) if head_in_order else None
        active_lineage_identities = self._active_folded_tail_identity_overrides(
            messages
        )
        folded_lineage = self._load_folded_tail_lineage(messages)
        if folded_lineage is not None:
            _folded_message, source_row = folded_lineage
            if int(source_row.get("store_id") or 0) <= int(
                self._last_compacted_store_id or 0
            ):
                candidates.append(source_row)
        retained_anchor_loader = getattr(
            self,
            "_load_retained_user_anchor_row",
            None,
        )
        if callable(retained_anchor_loader):
            retained_anchor = retained_anchor_loader()
            retained_store_id = int(
                retained_anchor.get("store_id") or 0
            ) if retained_anchor else 0
            if 0 < retained_store_id <= int(self._last_compacted_store_id or 0):
                retained_forms = self._stored_row_forms(retained_anchor)
                active_matches = sum(
                    1
                    for message in messages
                    if self._message_replay_identity(message, strip_carrier=False) in retained_forms
                )
                if active_matches == 1:
                    candidates.append(retained_anchor)
        if candidates:
            candidates = list(
                {
                    int(candidate.get("store_id") or 0): candidate
                    for candidate in candidates
                    if int(candidate.get("store_id") or 0) > 0
                }.values()
            )
            candidates.sort(key=lambda candidate: int(candidate["store_id"]))
        held = {}
        resolved = (self._host_uid_resolve(messages, excluded=exclude_store_ids, held=held)
                    if uid_first and uid_recognition_enabled(self) and any(m.get("message_uid") for m in messages) else {})
        if resolved:
            frontier = self._store_complete_frontier()
            anchors = {int(row["store_id"]) for row in candidates}
            uid_map = {id(messages[i]): int(row["store_id"]) for i, row in resolved.items()
                       if row["store_id"] > frontier or row["store_id"] in anchors}
            ordered = {}
            excluded = set(exclude_store_ids) | held.keys()
            fallback = [i for i in range(len(messages)) if i not in resolved]
            in_order = {"head_in_order": True} if head_in_order else {}
            if fallback:
                ordered = self._get_store_id_map_for_messages(
                    [messages[i] for i in fallback], [occurrences[i] for i in fallback] if occurrences else None,
                    exclude_store_ids=excluded.union(row["store_id"] for row in resolved.values()),
                    uid_first=False, **in_order)
            found = {**ordered, **uid_map}
            late = found.get(id(messages[head])) if head is not None else None
            if late is not None and any(found.get(id(m), late) < late for m in messages[head + 1:]):
                del found[id(messages[head])]
            return _UidStoreMap(found, lambda: self._get_store_id_map_for_messages(
                messages, occurrences, exclude_store_ids=excluded, uid_first=False, **in_order), held)
        next_candidate_after = self._last_compacted_store_id
        while True:
            page = self._store.get_session_messages_after(
                self._session_id,
                after_store_id=next_candidate_after,
            )
            if not page:
                break
            candidates.extend(page)
            next_candidate_after = page[-1]["store_id"]
        for source_session_id, range_start, range_end in self._load_compression_carry_ranges():
            next_candidate_id = max(
                int(self._last_compacted_store_id or 0),
                range_start,
            ) + 1
            while next_candidate_id <= range_end:
                page = self._store.get_range(
                    source_session_id,
                    start_id=next_candidate_id,
                    end_id=range_end,
                )
                if not page:
                    break
                candidates.extend(page)
                next_candidate_id = int(page[-1]["store_id"]) + 1
        # #1286: the re-key's coverage guard passes the stored rows an earlier map already claimed.
        candidates = list({
            int(candidate["store_id"]): candidate for candidate in candidates
            if int(candidate.get("store_id") or 0) > 0 and int(candidate["store_id"]) not in exclude_store_ids
        }.values())
        candidates.sort(key=lambda candidate: int(candidate["store_id"]))
        self._load_host_rewrite_overrides(candidates)

        live_identities: dict[int, tuple[Any, ...]] = {}

        def active_lineage_identity(
            message: Dict[str, Any],
        ) -> tuple[str, str, str, str, str]:
            return live_identities[id(message)]

        stored_identity_counts: dict[tuple[Any, ...], int] = {}
        stored_cleanup_identity_counts: dict[tuple[Any, ...], int] = {}
        # Capture each candidate's identity (and its cleanup variant) here - both
        # are already computed for the counts below, so this adds no work. The
        # match-probe loops reuse them instead of recomputing
        # _message_replay_identity(stored_row=True) for every (message, probe)
        # pair. That call is expensive when a stored row carries an externalized
        # payload (JSON canonicalization + a payload-file read), so eliminating
        # the O(candidates^2) recomputes removes repeated disk reads on
        # tool-output-heavy histories. Raw-placeholder identities stay lazy (see
        # the memo below) since most rows never need them.
        stored_identities: list[tuple[Any, ...]] = []
        stored_cleanup_identities: list[Optional[tuple[Any, ...]]] = []
        # A rewritten row admits its override and stored forms (state.db resends the latter).
        stored_alt_identities: list[Optional[tuple[Any, ...]]] = []
        for stored in candidates:
            identity = self._message_replay_identity(stored, stored_row=True)
            raw_identity = identity
            if self._host_rewrite_override_content(stored) is not None:
                identity = self._message_replay_identity(stored, stored_row=True, with_host_rewrite=True)
            alt = raw_identity if raw_identity != identity else _proof_user_identity(raw_identity)
            # No override (a restart hid the rewrite): the in-order mapper admits the trimmed form.
            stored_alt_identities.append(alt if alt != identity else None)
            if alt != identity:
                stored_identity_counts[alt] = stored_identity_counts.get(alt, 0) + 1
            stored_identities.append(identity)
            cleanup_identity = self._active_cleanup_replay_identity(identity)
            stored_cleanup_identities.append(cleanup_identity)
            stored_identity_counts[identity] = stored_identity_counts.get(identity, 0) + 1
            if cleanup_identity is not None:
                stored_cleanup_identity_counts[cleanup_identity] = (
                    stored_cleanup_identity_counts.get(cleanup_identity, 0) + 1
                )

        # #488: map occurrences, never bytes alone. ``occurrences`` is the caller's slice of its
        # COMPLETE list's projection (A2); compress() registers its admitted list once (F5).
        if occurrences is None:
            registry = getattr(self, "_compress_occurrences", None)
            occurrences, v4 = ([registry.get(id(m), (None, None)) for m in messages], True) if (
                registry is not None
            ) else self._replay_occurrences(messages)  # a copy or an aliased row is unproven
            occurrences = occurrences if v4 else None
        stored_forms = {*stored_identities, *filter(None, stored_alt_identities)}
        merge_append_digests = None  # computed once, only if a merged composite needs its remainder (F2)
        for msg, (entry, identity) in zip(messages, occurrences or [(None, None)] * len(messages)):
            if occurrences is None:  # no v4 proof in force (A5): lineage, full identity, else rc4's remainder
                full = self._message_replay_identity(msg, strip_carrier=False)
                identity = active_lineage_identities.get(id(msg)) or (
                    full if full in stored_forms else self._message_replay_identity(msg)
                )
            elif identity is None:  # a proven scaffold, or unproven under v4: FULL identity, no DAG strip (F1)
                identity = self._message_replay_identity(msg, strip_carrier=False)
            elif _merged_composite(entry):  # #499 (F2): its own whole row when stored; else its
                whole = self._message_replay_identity(msg, stored_row=True)  # remainder only when the
                if whole not in stored_forms and identity in stored_forms:  # proof's own output holds
                    if merge_append_digests is None:  # that row (a Hermes merge-append), never an older row
                        merge_append_digests = self._proof_output_effective_digests()
                    identity = identity if {
                        _commit_proof_identity_digest(identity), _commit_proof_identity_digest(_proof_user_identity(identity))
                    } & merge_append_digests else whole
                else:
                    identity = whole
            if live_identities.setdefault(id(msg), identity) != identity:  # one object, two occurrences (F6)
                live_identities[id(msg)] = self._message_replay_identity(msg, strip_carrier=False)
        active_identity_counts: dict[tuple[Any, ...], int] = {}
        for msg in messages:
            identity = active_lineage_identity(msg)
            active_identity_counts[identity] = active_identity_counts.get(identity, 0) + 1

        # Lazily memoize raw-placeholder identities: only the placeholder-ref
        # paths need them, and most histories have few (or none), so computing
        # them on demand keeps the common case free.
        _raw_placeholder_identity_cache: dict[int, tuple[str, str, str, str]] = {}

        def stored_raw_placeholder_identity(probe_idx: int) -> tuple[str, str, str, str]:
            cached = _raw_placeholder_identity_cache.get(probe_idx)
            if cached is None:
                cached = self._raw_externalized_placeholder_replay_identity(candidates[probe_idx])
                _raw_placeholder_identity_cache[probe_idx] = cached
            return cached
        active_surplus_skips: dict[tuple[Any, ...], int] = {}
        generated_surplus_skip_message_ids: set[int] = set()
        generated_placeholder_message_ids = getattr(
            self,
            "_generated_ignored_active_replay_placeholder_message_ids",
            set(),
        )
        for identity, active_count in active_identity_counts.items():
            wanted_cleanup_identity = self._active_cleanup_replay_identity(identity)
            stored_exact = stored_identity_counts.get(identity, 0)
            stored_cleanup = 0
            if wanted_cleanup_identity is not None:
                stored_cleanup = stored_cleanup_identity_counts.get(wanted_cleanup_identity, 0)
            stored_available = max(stored_exact, stored_cleanup)
            if active_count > stored_available:
                surplus_count = active_count - stored_available
                for msg in messages:
                    if surplus_count <= 0:
                        break
                    if id(msg) not in generated_placeholder_message_ids:
                        continue
                    if active_lineage_identity(msg) != identity:
                        continue
                    generated_surplus_skip_message_ids.add(id(msg))
                    surplus_count -= 1
                if surplus_count > 0:
                    active_surplus_skips[identity] = surplus_count
        # A row's forms share ONE occurrence (#498): per group of forms that trim alike,
        # the earliest active occurrences beyond the group's row count are surplus.
        group_rows: Counter = Counter()
        group_forms: dict[tuple[Any, ...], set] = {}
        for primary, alt in zip(stored_identities, stored_alt_identities):
            group_rows[_proof_user_identity(primary)] += 1
            group_forms.setdefault(_proof_user_identity(primary), set()).update({primary, alt} - {None})
        for group, forms in group_forms.items():
            surplus_count = sum(active_identity_counts.get(f, 0) - active_surplus_skips.get(f, 0) for f in forms)
            surplus_count, seen = surplus_count - group_rows[group], Counter()
            for msg in messages if surplus_count > 0 and len(forms) > 1 else ():
                identity = active_lineage_identity(msg)
                seen[identity] += 1
                if identity in forms and surplus_count > 0 and seen[identity] > active_surplus_skips.get(identity, 0):
                    active_surplus_skips[identity], surplus_count = seen[identity], surplus_count - 1

        placeholder_identity_counts: dict[tuple[str, str, str, str], int] = {}
        for msg in messages:
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                placeholder_identity_counts[raw_identity] = placeholder_identity_counts.get(raw_identity, 0) + 1
        self._current_compress_placeholder_identity_counts = placeholder_identity_counts

        def find_raw_placeholder_match_index(
            raw_identity: tuple[str, str, str, str],
            start_idx: int,
        ) -> int | None:
            probe_idx = start_idx
            while probe_idx < len(candidates):
                if stored_raw_placeholder_identity(probe_idx) == raw_identity:
                    return probe_idx
                probe_idx += 1
            return None

        def find_message_match_index(msg: Dict[str, Any], start_idx: int) -> int | None:
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                raw_match_idx = find_raw_placeholder_match_index(raw_identity, start_idx)
                if raw_match_idx is not None:
                    return raw_match_idx

            message_identity = active_lineage_identity(msg)
            wanted_cleanup_identity = self._active_cleanup_replay_identity(message_identity)
            probe_idx = start_idx
            while probe_idx < len(candidates):
                stored_identity = stored_identities[probe_idx]
                if message_identity in (stored_identity, stored_alt_identities[probe_idx]):
                    return probe_idx
                if (
                    wanted_cleanup_identity is not None
                    and stored_cleanup_identities[probe_idx] == wanted_cleanup_identity
                ):
                    return probe_idx
                probe_idx += 1
            return None

        def matched_remaining_message_ids(
            message_start_idx: int,
            start_store_idx: int,
            surplus_skips: dict[tuple[Any, ...], int],
        ) -> set[int]:
            matched_message_ids: set[int] = set()
            local_surplus_skips = dict(surplus_skips)
            probe_idx = start_store_idx
            for remaining_msg in messages[message_start_idx:]:
                msg_content = normalize_content_value(remaining_msg.get("content")) or ""
                if (
                    remaining_msg.get("store_id") is None
                    and self._content_has_externalized_placeholder_ref(msg_content)
                ):
                    raw_identity = self._raw_externalized_placeholder_replay_identity(remaining_msg)
                    raw_match_idx = find_raw_placeholder_match_index(raw_identity, probe_idx)
                    if raw_match_idx is not None:
                        matched_message_ids.add(id(remaining_msg))
                        probe_idx = raw_match_idx + 1
                        continue
                message_identity = active_lineage_identity(remaining_msg)
                if id(remaining_msg) in generated_surplus_skip_message_ids:
                    continue
                surplus = local_surplus_skips.get(message_identity, 0)
                if surplus > 0:
                    local_surplus_skips[message_identity] = surplus - 1
                    continue
                match_idx = find_message_match_index(remaining_msg, probe_idx)
                if match_idx is None:
                    continue
                matched_message_ids.add(id(remaining_msg))
                probe_idx = match_idx + 1
            return matched_message_ids

        ids_by_message_id: dict[int, int] = {}
        store_idx = 0
        for msg_idx, msg in enumerate(messages):
            msg_content = normalize_content_value(msg.get("content")) or ""
            if id(msg) not in late_messages and msg.get("store_id") is None and (
                    self._content_has_externalized_placeholder_ref(msg_content)):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                if placeholder_identity_counts.get(raw_identity, 0) > 1:
                    match_idx = find_raw_placeholder_match_index(raw_identity, store_idx)
                    if match_idx is not None:
                        ids_by_message_id[id(msg)] = candidates[match_idx]["store_id"]
                        store_idx = match_idx + 1
                else:
                    # Prefer a later duplicate only when it does not orphan
                    # later active messages that still need monotonic mapping.
                    first_match_idx = find_raw_placeholder_match_index(raw_identity, store_idx)
                    if first_match_idx is not None:
                        baseline_suffix_ids = matched_remaining_message_ids(
                            msg_idx + 1,
                            first_match_idx + 1,
                            active_surplus_skips,
                        )
                    else:
                        baseline_suffix_ids = set()
                    probe_idx = len(candidates) - 1
                    while first_match_idx is not None and probe_idx >= first_match_idx:
                        stored = candidates[probe_idx]
                        if stored_raw_placeholder_identity(probe_idx) == raw_identity:
                            candidate_suffix_ids = matched_remaining_message_ids(
                                msg_idx + 1,
                                probe_idx + 1,
                                active_surplus_skips,
                            )
                            if not baseline_suffix_ids.issubset(candidate_suffix_ids):
                                probe_idx -= 1
                                continue
                            ids_by_message_id[id(msg)] = stored["store_id"]
                            store_idx = probe_idx + 1
                            break
                        probe_idx -= 1
                if id(msg) in ids_by_message_id:
                    continue
            message_identity = active_lineage_identity(msg)
            if id(msg) in generated_surplus_skip_message_ids:
                continue
            surplus = active_surplus_skips.get(message_identity, 0)
            if surplus > 0:
                active_surplus_skips[message_identity] = surplus - 1
                continue
            if id(msg) in late_messages:
                continue
            match_idx = find_message_match_index(msg, store_idx)
            if msg_idx == head and match_idx is not None and match_idx > store_idx and not (
                    matched_remaining_message_ids(msg_idx + 1, store_idx, active_surplus_skips)
                    <= matched_remaining_message_ids(msg_idx + 1, match_idx + 1, active_surplus_skips)):
                continue
            if match_idx is not None:
                ids_by_message_id[id(msg)] = candidates[match_idx]["store_id"]
                store_idx = match_idx + 1

        return ids_by_message_id

    def _leading_carrier_index(self, messages) -> Optional[int]:
        """The place of the first message behind the system prompt when it is our own summary with a text behind it."""
        head = next((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") != "system"), None)
        return head if head is not None and self._generated_context_carrier_remainder(messages[head]) is not None else None
