"""The history that a client of Hermes' OpenAI-compatible API sends along with each request (#4135).

Without ``X-Hermes-Session-Id`` the client sends earlier texts without IDs, times or the tool rows
that Hermes kept in between. Match those texts in order, leaving the stamped turn to the host ID checks.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .compress_run import client_spans
from .config import identity_anchor_enabled
from .host_uid import _valid_uid
from .store import _MESSAGE_SELECT_COLUMNS, _normalize_observed_at

CLIENT_PLACE = "client_place"  # message_relations: a row stored out of its place in a client's chat
_HOST_KEYS = ("message_uid", "timestamp", "_row_id", "_absorbed_message_uids", "tool_calls", "tool_call_id")


def client_rows(messages: List[Dict[str, Any]]) -> int:
    """How many rows in front came from a client: texts without id and time, before rows that this host gave both.
    0 for every other list: one of a host that gives no ids, one with a system prompt or a tool row among them."""
    for count, message in enumerate(messages):
        if _valid_uid(message.get("message_uid")) and _normalize_observed_at(message.get("timestamp")) is not None:
            # Hermes joins questions that follow each other. The joined row has no id and holds the new question.
            joined = count and message.get("role") == "assistant" and messages[count - 1].get("role") == "user"
            return count - bool(joined)
        if message.get("role") not in ("user", "assistant") or any(message.get(key) for key in _HOST_KEYS):
            return 0
    return 0


def in_order(wanted: list, stored: List[set]) -> Dict[int, int]:
    """The most pairs (i, j) that rise in both lists, with ``wanted[i]`` in ``stored[j]``: the longest common
    subsequence, a bit per stored row. Of equally long ones the later rows of ``wanted`` are left without a partner."""
    pairs, j = {}, len(stored) - 1
    for i in range(len(wanted) - 1, -1, -1):  # mostly the store holds all of them
        while j >= 0 and wanted[i] not in stored[j]:
            j -= 1
        if j < 0:
            break
        pairs[i], j = j, j - 1
    else:
        return pairs
    places: Dict[Any, int] = defaultdict(int)
    asked = set(wanted)  # a number as wide as the store for each of its texts would fill the memory of a big shared session
    for j, keys in enumerate(stored):
        for key in keys & asked:
            places[key] |= 1 << j
    full = row = (1 << len(stored)) - 1
    rows = [row]
    for key in wanted:
        hit = row & places.get(key, 0)
        row = ((row + hit) | (row - hit)) & full
        rows.append(row)
    pairs, below = {}, full
    found = (~row & below).bit_count()
    for i in range(len(wanted) - 1, -1, -1):
        if (~rows[i] & below).bit_count() == found:
            continue
        j = (~rows[i + 1] & below).bit_length() - 1
        pairs[i], below, found = j, (1 << j) - 1, found - 1
    return pairs


class ClientHistoryMixin:
    def _client_history(self, messages, identity_messages, ignored) -> Optional[Tuple[Dict[int, int], Dict[int, int]]]:
        """({index: store id} of the client's rows that this session holds, {index: place} of the others). None for any
        other list. A stamped API opening has no client rows to match.

        An edit need not bring along the other half of its turn. A row added after its neighbours
        is remembered by its place in the client's chat or by the question it arrived with."""
        # Without the anchor nothing recognises the stamped rows behind the client's by their time: today's matching then.
        if not self._session_id or self._session_platform != "api_server" or not identity_anchor_enabled():
            return None
        count = client_rows(messages)
        # Two clients can open the same session with the same question. For a single stamped
        # turn let the occurrence matcher see every row, even when the entire turn reads alike.
        if (not count and messages and messages[0].get("role") == "user"
                and all(row.get("role") in ("assistant", "tool") for row in messages[1:])
                and all(_valid_uid(row.get("message_uid")) and _normalize_observed_at(row.get("timestamp")) is not None
                        and not row.get("_absorbed_message_uids") for row in messages)
                and not self._identity_is_lcm_scaffold(messages[0], verified=True)):
            return {}, {}
        if not count or any(self._identity_is_lcm_scaffold(row, verified=True) for row in messages[:count]):
            return None
        conn, places = self._store._conn, {}
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_relations'").fetchone():
            places = dict(conn.execute(
                "SELECT r.store_id, r.ordinal FROM messages m JOIN message_relations r ON r.store_id = m.store_id "
                "WHERE m.session_id = ? AND r.kind = ?", (self._session_id, CLIENT_PLACE)))
        streams, joints = {}, defaultdict(list)
        keys, ids, late, replies = [], [], defaultdict(list), []
        for stored in conn.execute(
                f"SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages WHERE session_id = ? AND role IN ('user', 'assistant') "
                "AND (content != '' OR tool_calls IS NULL) ORDER BY store_id", (self._session_id,)):
            row = {**self._store._row_to_dict(stored), "tool_calls": None}
            text = self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)[1].strip()
            role, sid = row["role"], row["store_id"]
            if sid in places:
                late[role, text].append((sid, places[sid], len(keys)))
                continue
            keys.append({(role, text)})
            ids.append(sid)
            if role == "user":
                replies.clear()
            else:
                replies.append(text)
                if len(replies) > 1:  # A stream shows the texts of a turn as one answer.
                    joints[" ".join(" ".join(replies).split())].append(tuple(replies))
                    for separator in (" ", "\n\n"):
                        joined = separator.join(replies)
                        keys[-1].add((role, joined))
                        streams[sid, joined] = tuple(ids[-len(replies):])
        if not keys and not late:
            return None
        whole = set().union(*keys)
        wanted, texts, ends = [], {}, {}
        for i in range(count):
            if ignored[i]:
                continue
            role = messages[i]["role"]
            text = texts[i] = self._message_replay_identity(identity_messages[i], strip_carrier=False)[1].strip()
            # Hermes streams the raw pieces but stores them stripped. Only the joints
            # may differ. Check the original pieces verbatim, including internal blanks.
            if role == "assistant" and (role, text) not in whole:
                for pieces in joints.get(" ".join(text.split()), ()):
                    if re.fullmatch(r"\s+".join(map(re.escape, pieces)), text):
                        text = " ".join(pieces)
                        break
            # Deleting an answer can join two already stored questions. Require both in order.
            parts = text.split("\n\n") if "\n\n" in text and (role, text) not in whole else [text]
            wanted.extend((role, part) for part in parts)
            ends[i] = range(len(wanted) - len(parts), len(wanted))
        pairs = in_order(wanted, keys)
        # A partial paragraph match proves nothing and can take another answer's place.
        partial = {j for span in ends.values() if 0 < sum(j in pairs for j in span) < len(span) for j in span}
        if partial:
            remaining = [j for j in range(len(wanted)) if j not in partial]
            pairs = {remaining[j]: k for j, k in in_order([wanted[j] for j in remaining], keys).items()}
        known, seen, parts_by_row = {}, {}, {}
        for i, span in ends.items():
            if all(j in pairs for j in span):
                known[i] = ids[pairs[span[-1]]]
                parts_by_row[i] = tuple(sid for j in span for sid in
                                        streams.get((ids[pairs[j]], wanted[j][1]), (ids[pairs[j]],)))
                if messages[i]["role"] == "user":
                    seen[pairs[span[0]]] = i
        others, digest = {}, hashlib.blake2b(digest_size=7)
        for i, text in texts.items() if len(known) < len(texts) else ():
            digest.update(json.dumps([messages[i]["role"], text]).encode())
            if i in known:
                continue
            place, rows = int.from_bytes(digest.digest(), "big"), late.get((messages[i]["role"], text), [])
            row = next((row for row in rows if row[1] == place), None) or next((row for row in rows if seen.get(row[2], -1) > i), None)
            if row is not None:
                rows.remove(row)
                known[i] = row[0]
            else:
                others[i] = place
        # A map to the last row lets the leaf read the intervening calls and results from the store.
        # On replay check every part against leaf sources, even when a join took several leaves.
        spans = client_spans(self)
        if spans is not None:
            spans.update((i, parts_by_row.get(i, (last,))) for i, last in known.items())
        return known, others
