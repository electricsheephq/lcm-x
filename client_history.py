"""The history that a client of Hermes' OpenAI-compatible API sends along with each request (#4135).

Without ``X-Hermes-Session-Id`` Hermes takes the chat from the request: texts only, without the message id and the time
that Hermes gives its own rows, and without the tool calls and results, which the client never saw. LCM-X stored all of
it in earlier requests, from rows that had both. So neither the ids nor the order of the whole store can say what is known,
and the rows are compared as what they are: the turns of a chat, in order, against the stored turns.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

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
    for j, keys in enumerate(stored):
        for key in keys:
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
        other list and for an empty session.

        A question and its answer are known together, in the order of the chat: a question that never got through is new,
        although one that did had the same words. An edited text brings its turn along. Such rows are stored behind later
        ones, so each is remembered with its ``place``, a digest of the chat up to it. It is the same row again after the
        same beginning, or in front of the question that it was stored with."""
        count = client_rows(messages) if self._session_id else 0
        if not count or any(self._identity_is_lcm_scaffold(row, verified=True) for row in messages[:count]):
            return None
        conn, places = self._store._conn, {}
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_relations'").fetchone():
            places = dict(conn.execute(
                "SELECT r.store_id, r.ordinal FROM messages m JOIN message_relations r ON r.store_id = m.store_id "
                "WHERE m.session_id = ? AND r.kind = ?", (self._session_id, CLIENT_PLACE)))
        turns, late = [(None, None, [])], defaultdict(list)  # (id, question, [(id, answer)]); {(role, text): [(id, place, turn)]}
        for stored in conn.execute(
                f"SELECT {_MESSAGE_SELECT_COLUMNS} FROM messages WHERE session_id = ? AND role IN ('user', 'assistant') "
                "AND (content != '' OR tool_calls IS NULL) ORDER BY store_id", (self._session_id,)):
            row = {**self._store._row_to_dict(stored), "tool_calls": None}
            text = self._message_replay_identity(row, stored_row=True, allow_pruned_tool_alias=False)[1].strip()
            if row["store_id"] in places:
                late[row["role"], text].append((row["store_id"], places[row["store_id"]], len(turns)))
            elif row["role"] == "user":
                turns.append((row["store_id"], text, []))
            else:
                turns[-1][2].append((row["store_id"], text))
        if len(turns) == 1 and not turns[0][2] and not late:
            return None
        keys, streams = [], {}
        for _id, question, answers in turns:
            keys.append({(question, text) for _id, text in answers} or {(question, None)})
            if len(answers) > 1:  # a stream shows the texts of a turn as one
                shown = "".join("".join(text.split()) for _id, text in answers)
                keys[-1].add((question, streams.setdefault(shown, (shown,))))
        stored_keys, texts, asked = set().union(*keys), {}, []  # asked: [question's index, answer's index]
        for i in range(count):
            if ignored[i]:
                continue
            texts[i] = self._message_replay_identity(identity_messages[i], strip_carrier=False)[1].strip()
            if messages[i]["role"] == "user":
                asked.append([i, None])
            elif asked and asked[-1][1] is None:
                asked[-1][1] = i
            else:
                asked.append([None, i])
        wanted = []
        for question, answer in asked:
            key = texts.get(question), texts.get(answer)
            if streams and answer is not None and key not in stored_keys:
                key = key[0], streams.get("".join(key[1].split()), key[1])
            wanted.append(key)
        known, seen = {}, {}
        for at, turn in in_order(wanted, keys).items():
            (question, answer), (store_id, _text, answers) = asked[at], turns[turn]
            if question is not None:
                known[question], seen[turn] = store_id, question
            if answer is not None:
                known[answer] = next((store_id for store_id, text in answers if text == texts[answer]), answers[-1][0])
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
        return known, others
