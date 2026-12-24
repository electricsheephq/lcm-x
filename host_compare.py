"""Compare Hermes' own rows with LCM-X's and store what is missing (#3805).

Hermes keeps every row in state.db; LCM-X gets lists. A turn that is cut, a refused question, a crash and a row
written outside a turn may never come with a list. Rows are compared by the id Hermes gives a message
(``message_uid``, bound to a stored row in ``host_uid_bindings``), never by position.

A session that is still used brings its visible rows itself, so there only the rows no list will ever bring are taken:
the ones Hermes took back, refused or archived, and the ones that stand before a stored row. A session that was left (a stopped turn, one that ended, or one with no
engine here and no running turn) gets every missing row. ``host_compared:<home>`` holds how far Hermes' rows were read
(its row ids count over all sessions) and where a session that still had unstored rows starts again. It begins at the
newest row on the first start (``stored``: ours at that time), so an updated store takes in nothing old.
"""
import copy
import hashlib
import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from itertools import takewhile
from pathlib import Path

from .engine_registry import live_bound_session_ids
from .host_uid import HostUidShadowMixin, _valid_uid, host_message_uid_mode
from .ingest_persisted import _is_hermes_persisted_output_marker, recover_hermes_persisted_output_with_file_stat
from .ingest_protection import protect_messages_for_ingest
from .maintenance_scheduler import _HOST_ROW_RECOVERY_SCHEDULER
from .message_analysis import _tool_call_id, _tool_result_names
from .message_content import canonical_value, normalize_content_value
from .session_patterns import build_session_match_keys, compile_session_patterns, matches_session_pattern
from .tokens import count_message_tokens

logger = logging.getLogger(__name__)
_KINDS = ("canonical", "version", "alias_candidate", "engine", "part")  # any of them: LCM-X has seen this message
_COLUMNS = {"id", "session_id", "role", "content", "tool_calls", "tool_call_id", "tool_name", "timestamp", "active",
            "compacted", "_compressed_summary", "display_kind", "message_uid"}
_JSON_CONTENT = "\x00json:"  # Hermes' mark of a content that is a list
_MAX_ROWS = 2000  # Hermes rows of one session per run; the rest stays open for the next one
_FEW = 500  # new Hermes rows that are simply looked at again next time, before the place is written down
_LOCK = threading.Lock()
_LEFT: dict = {}  # (database, home) -> sessions whose turn was cut
_STORED: set = set()  # (database, session) the comparison stored rows for; the session's next ingest takes it out
_SAID: set = set()  # failures that were already shown as a warning in this process


def _open(path, timeout=1.0):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=timeout)
    conn.row_factory = sqlite3.Row
    return conn


def _say(what, exc) -> None:
    """A failure is shown once as a warning, by its kind and never with a message's text; after that only in the debug log."""
    with _LOCK:
        first = (what, type(exc).__name__) not in _SAID
        _SAID.add((what, type(exc).__name__))
    logger.log(logging.WARNING if first else logging.DEBUG, "LCM comparison with Hermes' rows: %s (%s); tries again later", what, type(exc).__name__)


def _one_row(conn, sql, *values) -> list:
    """``sql`` gives one JSON list. Python's sqlite3 hands over the interpreter lock at every row it reads, and beside a busy
    thread each one takes up to 5 ms to come back: 40,000 rows are minutes, one row that holds them all is not."""
    return json.loads(conn.execute(sql, values).fetchone()[0])


def _known(conn, lineage, uids) -> set:
    """Which of these messages LCM-X has seen."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='host_uid_bindings'").fetchone():
        return set()
    return set(_one_row(conn, "SELECT json_group_array(uid) FROM host_uid_bindings WHERE lineage_key=? AND uid IN (SELECT value FROM json_each(?)) "
                              "AND kind IN (SELECT value FROM json_each(?))", lineage, json.dumps(sorted(uids)), json.dumps(_KINDS)))


def _readable(host) -> bool:
    """A Hermes that names its messages and its running turns (1.0.2 and newer). An older one is left alone."""
    return host.execute(
        "SELECT COUNT(*) FROM pragma_table_info('messages') WHERE name IN (SELECT value FROM json_each(?)) "
        "AND EXISTS (SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_turn_leases')", (json.dumps(sorted(_COLUMNS)),)).fetchone()[0] == len(_COLUMNS)


def _tag(path) -> str:
    return hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:16]


def _lineage(path, sid):
    root = HostUidShadowMixin._host_uid_read_lineage(None, Path(path), sid)[0]
    return (f"{_tag(path)}:{root}", root) if root is not None else (None, None)


def _message(row) -> dict:
    """One row of Hermes as the list would hold it."""
    content = row["content"]
    if isinstance(content, str) and content.startswith(_JSON_CONTENT):
        try:
            content = json.loads(content[len(_JSON_CONTENT):])
        except ValueError:
            pass
    if isinstance(content, str) and row["role"] != "tool":
        content = content.strip()  # as Hermes does when it loads a chat
    out = {"role": row["role"], "content": content, "timestamp": row["timestamp"], "message_uid": row["message_uid"]}
    for key in ("tool_call_id", "tool_name", "display_kind"):
        if row[key]:
            out[key] = row[key]
    if row["tool_calls"]:
        out["tool_calls"] = json.loads(row["tool_calls"])
    return out


def _not_stored_before(host, conn, lineage, info, begin) -> list:
    """The rows at the end of a chat that were there before the first start and that no list had brought yet: the version
    before kept a cut turn waiting for the next list. They go in with the first new row, or they would stand behind it. Only
    behind a row that is known by its id and the last one stored, or if nothing of the chat is stored. Else the list decides."""
    sid = info["id"]
    rows = sorted(_one_row(
        host, "SELECT json_group_array(json_array(id, message_uid, role)) FROM (SELECT id, message_uid, role FROM messages WHERE id<=? AND session_id=? AND active=1 "
        "AND role IN ('user','assistant','tool') AND NOT COALESCE(_compressed_summary,0) ORDER BY id DESC LIMIT ?)", begin, sid, _MAX_ROWS), reverse=True)
    known = _known(conn, lineage, {uid for _id, uid, _role in rows if _valid_uid(uid)})
    at = next((i for i, (_id, uid, _role) in enumerate(rows) if uid in known), len(rows))
    if not all(_valid_uid(uid) for _id, uid, _role in rows[:at]):
        return []
    if at == len(rows):
        behind = 0 if len(rows) < _MAX_ROWS and not info["parent_session_id"] else None
    elif at and rows[at][2] == rows[at - 1][2] != "tool":
        behind = None  # it can be in the stored row before it, which Hermes joined
    else:
        behind = conn.execute("SELECT MAX(store_id) FROM host_uid_bindings WHERE lineage_key=? AND uid=?", (lineage, rows[at][1])).fetchone()[0]
    if behind is None or conn.execute("SELECT 1 FROM messages WHERE session_id=? AND store_id>? LIMIT 1", (sid, behind)).fetchone():
        return []
    return [row_id for row_id, _uid, _role in rows[:at]]


def _missing(host, conn, path, info, after, begin, whole) -> tuple[list, int | None]:
    """Hermes' rows of one session that LCM-X never got, and the first row id to look at again (None: nothing open).
    ``whole`` answers whether the session was left, so that no list will follow; it is asked only when a row is missing."""
    copies, sid = {}, info["id"]
    rows = sorted(_one_row(
        host, "SELECT json_group_array(json_array(id, message_uid, active)) FROM (SELECT id, message_uid, active FROM messages WHERE id>? AND session_id=? "
        "AND role IN ('user','assistant','tool') AND NOT COALESCE(_compressed_summary,0) ORDER BY id LIMIT ?)", after, sid, _MAX_ROWS))
    for row_id, uid, active in rows:
        if _valid_uid(uid):
            copies.setdefault(uid, []).append((row_id, active))  # a compaction writes kept rows anew, under their ids
    again = rows[-1][0] + 1 if len(rows) == _MAX_ROWS else None
    lineage, root = _lineage(path, sid) if copies else (None, None)
    if lineage is None:
        return [], (after + 1 if copies else again)
    known = _known(conn, lineage, copies)
    missing = {uid: group for uid, group in copies.items() if uid not in known}
    whole = bool(missing) and whole()
    # What stands before a row that no list will bring is taken with it, or the rows would change their order. What stands
    # before a stored row was passed over: the lists went on without it (#2116: ``hermes send`` during a turn).
    last = max((group[0][0] for uid, group in copies.items() if uid in known or whole or not any(active for _id, active in group)), default=0)
    coming = {uid for uid, group in missing.items() if group[0][0] > last}
    if coming:
        again = min(again or 2**63, min(missing[uid][0][0] for uid in coming))
    if missing.keys() - coming:  # copies of rows from before the first start, or of the chat a compaction split this one from. A row
        # that had no id then has got one of its own in the copy: the words are the same, and the time or (a tool result) the call
        old = "SELECT 1 FROM messages AS p WHERE (p.session_id=:sid AND p.id<=:begin OR p.session_id=:parent) AND p.role=m.role AND p.content IS m.content AND "
        coming.update(json.loads(host.execute(
            "SELECT json_group_array(message_uid) FROM messages AS m WHERE session_id=:sid AND id>:begin AND message_uid IN (SELECT value FROM json_each(:asked)) "
            "AND (EXISTS (SELECT 1 FROM messages AS p WHERE (p.session_id=:sid AND p.id<=:begin OR p.session_id=:parent) AND p.message_uid=m.message_uid) "
            f"OR EXISTS ({old} p.timestamp=m.timestamp) OR m.role='tool' AND EXISTS ({old} p.tool_call_id=m.tool_call_id AND p.tool_call_id<>''))",
            {"sid": sid, "begin": begin, "parent": "" if root == sid else info["parent_session_id"], "asked": json.dumps(sorted(missing.keys() - coming))}).fetchone()[0]))
    if ids := [group[0][0] for uid, group in missing.items() if uid not in coming]:
        ids += _not_stored_before(host, conn, lineage, info, begin)
    return host.execute("SELECT * FROM messages WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id", (json.dumps(ids),)).fetchall() if ids else [], again


def _joined_of(message, parts) -> bool:
    """Whether a user row of the list is exactly these rows of Hermes, one after the other."""
    texts = [_message(row)["content"] if row else None for row in parts]
    return isinstance(message["content"], str) and all(isinstance(text, str) and text for text in texts) and message["content"].strip() == "\n\n".join(texts)


def _in_call_order(messages) -> list:
    """Hermes writes the results of parallel calls as they finish and loads them in the order of the calls."""
    out, calls, results = [], {}, []
    for message in [*messages, None]:
        if message is None or message["role"] != "tool":
            out += sorted(results, key=lambda m: calls.get(m.get("tool_call_id"), len(calls)))
            calls, results = {_tool_call_id(call): i for i, call in enumerate((message or {}).get("tool_calls") or ())}, []
            out += [message] if message else []
        else:
            results.append(message)
    return out


def _content_key(message) -> tuple:
    if message.get("role") == "tool":
        return "tool", str(message.get("tool_call_id") or "")
    calls = message.get("tool_calls") or ()
    return message.get("role"), (normalize_content_value(message.get("content")) or "").strip(), *map(_tool_call_id, calls)


def _store_rows(engine, path, info, rows) -> int:
    """Store ``rows`` at the end of their session, each with its id. Runs on the engine that is bound or on a detached one."""
    store, config, home, sid = engine._store, engine._config, engine._hermes_home, info["id"]
    lineage = _lineage(path, sid)[0]
    messages = []
    for message in (canonical_value(_message(row)) for row in rows):
        text = normalize_content_value(message.get("content")) or ""
        if engine._matches_ignore_message_patterns(message) or engine._host_uid_whole_scaffold(message) or text.startswith("[CONTEXT COMPACTION"):
            continue  # the last one is a summary Hermes wrote itself
        if message["role"] == "tool" and _is_hermes_persisted_output_marker(text):
            recovered = recover_hermes_persisted_output_with_file_stat(text, hermes_home=home)
            message = {**message, "content": recovered[0]} if recovered else message
        messages.append(message)
    if not messages or lineage is None:
        return 0
    messages = _in_call_order(messages)
    names = _tool_result_names(messages)
    protected = protect_messages_for_ingest(
        messages, config=config, hermes_home=home, session_id=sid, context_window_tokens=engine.context_length,
        tool_name_hints=[names.get(i, "") or m.get("tool_name", "") for i, m in enumerate(messages)])
    tokens = [count_message_tokens(m) for m in protected]
    conn, unnamed = store.connection, {}
    no_id = "NOT EXISTS (SELECT 1 FROM host_uid_bindings AS b WHERE b.store_id=m.store_id AND b.kind IN ('canonical','version'))" if store._host_uid_table_exists() else "1"

    keys = [_content_key(message) for message in messages]
    asked = [json.dumps(sorted(values)) for values in (
        {key[1] for key in keys if key[0] == "tool"}, {key[2] for key in keys if key[0] != "tool" and len(key) > 2},
        {key[1] for key in keys if key[0] != "tool" and len(key) == 2})]

    def read_unnamed(after) -> None:
        for store_id, *values in conn.execute(
                "SELECT store_id, role, content, tool_call_id, tool_calls FROM messages AS m WHERE session_id=? AND store_id>? AND ("
                "role='tool' AND tool_call_id IN (SELECT value FROM json_each(?)) "
                "OR role<>'tool' AND EXISTS (SELECT 1 FROM json_each(?) WHERE instr(m.tool_calls, value)) "
                f"OR role<>'tool' AND COALESCE(tool_calls,'') IN ('','[]') AND trim(COALESCE(content,''), char(32,9,10,11,12,13)) IN (SELECT value FROM json_each(?))) AND {no_id}",
                (sid, after, *asked)):
            row = dict(zip(("role", "content", "tool_call_id", "tool_calls"), values))
            row["tool_calls"] = json.loads(row["tool_calls"] or "[]")
            unnamed.setdefault(_content_key(row), []).append(int(store_id))

    # A row stored without an id (its list came without one, or it is the rest of a joined row) is the same message. Not one
    # from before the first start: no list of that time can hold a message Hermes wrote since, only the same short words.
    first = (_read_state(conn, "host_compared:" + _tag(path)) or {}).get("stored", 0)
    top = conn.execute("SELECT COALESCE(MAX(store_id),0) FROM messages").fetchone()[0]
    read_unnamed(first)  # before the write lock; what came since is read under it
    with store.atomic(immediate=True):
        known = store.host_uid_bindings_for(lineage, [m["message_uid"] for m in messages], _KINDS)
        read_unnamed(top)
        bound, new = [], []
        for i, message in enumerate(messages):
            if message["message_uid"] in known:
                continue
            same = unnamed.get(_content_key(message)) or []
            while same and not conn.execute(f"SELECT 1 FROM messages AS m WHERE store_id=? AND {no_id}", (same[0],)).fetchone():
                same.pop(0)
            if same:
                bound.append((same.pop(0), message["message_uid"], "canonical", "compared"))
            else:
                new.append(i)
        owner = conn.execute("SELECT conversation_id FROM messages WHERE session_id=? ORDER BY store_id DESC LIMIT 1", (sid,)).fetchone()
        life = None if owner else engine._lifecycle.get_by_session(sid)
        ids = store._append_protected_batch(
            sid, [protected[i] for i in new], [tokens[i] for i in new], source=info["source"] or "",
            conversation_id=owner[0] if owner else life.conversation_id if life else info["session_key"] or sid,
            metadata_messages=[messages[i] for i in new],
            metadata_factory=lambda msg, store_id: engine._real_user_scaffold_metadata_rows(msg, store_id, bound=False)) if new else []
        store.add_host_uid_bindings(lineage, bound + [(s, messages[i]["message_uid"], "canonical", "stored_new") for s, i in zip(ids, new)])
    if ids:
        with _LOCK:
            _STORED.add((store.db_identity, sid))
        logger.info("LCM stored %d rows that Hermes had and no list brought: session=%s", len(ids), hashlib.sha256(sid.encode()).hexdigest()[:12])
    return len(ids)


def _session(host, sid):
    row = host.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    return dict(row) if row else None


def _passed_over(info, config, names) -> bool:
    """Sub-agents, whose own path stores them (#1931), and sessions the operator keeps out. ``names`` asks where LCM-X knows
    the chat from: Hermes' own word for it can be another one ("local" for the app), and then no pattern would match. A chat
    without such a name stays out as soon as anything is kept out."""
    if info.get("source") in ("subagent", "tool"):
        return True
    if not (kept_out := [*config.ignore_session_patterns, *config.stateless_session_patterns]):
        return False
    known = names()
    return not known or any(matches_session_pattern(build_session_match_keys(info["id"], platform=name or ""), compile_session_patterns(kept_out))
                            for name in {*known, info.get("source")})


def _read_state(conn, key):
    row = conn.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _newest(host) -> int:
    return host.execute("SELECT COALESCE(MAX(id),0) FROM messages").fetchone()[0]


def _put_back(state, newest) -> dict:
    """Hermes' newest row is older than the place that was reached: an earlier state.db was put back, or its newest chat was
    deleted. Go on from its newest row, or nothing would be compared until the ids have caught up."""
    return {**state, "through": newest, "begin": min(state["begin"], newest)} if newest < state["through"] else state


def _compare_all(engine_cls, config, home, db_path, path, window, left) -> None:
    """Every session with Hermes rows that were not compared yet. It looks first, with two reading connections: after an
    ordinary turn every row is known, and nothing else happens. Only what is missing opens an engine."""
    key, found, still_open = "host_compared:" + _tag(path), [], {}
    with closing(_open(path)) as host, closing(_open(db_path)) as ours:
        if not _readable(host) or (state := _read_state(ours, key)) is None:
            return
        reached, newest = state["through"], _newest(host)
        state = _put_back(state, newest)
        seen = {row[0]: int(row[1]) - 1 for row in host.execute(
            "SELECT session_id, MIN(id) FROM messages WHERE id>? AND id<=? GROUP BY session_id", (state["through"], newest))}
        seen.update({sid: first - 1 for sid, first in state["open"].items()})
        live, now = live_bound_session_ids(), time.time()
        for sid, after in seen.items():
            try:
                info = _session(host, sid)
                if info is None or _passed_over(info, config, lambda: [row[0] for row in ours.execute(
                        "SELECT DISTINCT source FROM messages WHERE session_id=?", (sid,))]):
                    continue
                rows, again = _missing(host, ours, path, info, after, state["begin"], lambda: sid in left or (
                    info["ended_at"] is not None or sid not in live) and not host.execute(
                        "SELECT 1 FROM session_turn_leases WHERE conversation_id=? AND expires_at>?", (_lineage(path, sid)[1], now)).fetchone())
                found += [(info, rows, after)] if rows else []
            except sqlite3.OperationalError:
                raise  # a database that is busy: all of it again after the next turn
            except Exception as exc:  # one chat that can't be compared must not hold up the others
                _say("a chat could not be compared", exc)
                again = after + 1
            if again is not None:
                still_open[sid] = again
    if not found and 0 <= newest - reached < _FEW:
        return
    det = engine_cls(config=copy.deepcopy(config), hermes_home=home)
    det._discard_prepared_leaves = lambda: None
    try:
        store = det._store
        if Path(store.db_path).resolve() != Path(db_path):
            return
        det.context_length = window
        for info, rows, after in found:
            try:
                _store_rows(det, path, info, rows)
            except sqlite3.OperationalError:
                raise
            except Exception as exc:
                _say("the missing rows of a chat could not be stored", exc)
                still_open[info["id"]] = after + 1

        with store.atomic(immediate=True):
            was = _read_state(store.connection, key) or state
            further = newest >= reached and was["through"] > newest
            was = _put_back(was, newest) if newest < reached else {**was, "through": max(was["through"], newest)}
            # Another Hermes process that got further meanwhile can have noted a turn this one did not see: that note stays.
            kept = {s: f for s, f in was["open"].items() if s not in seen or further}
            was["open"] = {s: min(kept.get(s, f), f) for s, f in {**kept, **still_open}.items()}
            store.connection.execute("UPDATE metadata SET value=? WHERE key=?", (json.dumps(was, sort_keys=True), key))
    finally:
        det._close_storage()


class HostCompareMixin:
    def _host_compare_on(self) -> bool:
        """Not without Hermes' message ids, and not beside ``host_row_recovery_enabled``: that one looks for the same rows by position."""
        return host_message_uid_mode() != "off" and not self._config.host_row_recovery_enabled

    def _host_taken_back(self, store_ids) -> set:
        """Which stored rows Hermes took back (/undo, /retry) or refused: no copy of theirs is in the chat any more."""
        try:
            if not store_ids or not self._host_compare_on():
                return set()
            lineage, path, uids, sessions = self._host_uid_lineage_key()[0], self._state_db_path(), {}, set()
            if not lineage or not self._store._host_uid_table_exists():
                return set()
            for store_id, uid, session_id in _one_row(
                    self._store.connection, "SELECT json_group_array(json_array(b.store_id, b.uid, m.session_id)) FROM host_uid_bindings AS b JOIN messages AS m ON m.store_id=b.store_id "
                    "WHERE b.store_id IN (SELECT value FROM json_each(?)) AND b.lineage_key=? AND b.kind IN ('canonical','version')", json.dumps(sorted(map(int, store_ids))), lineage):
                uids.setdefault(store_id, set()).add(uid)
                sessions.add(session_id)
            if not uids:
                return set()
            asked = json.dumps(sorted(sessions))
            with closing(_open(path)) as host:  # a row still shown or only summarized away counts, in whichever of the sessions
                gone = set(_one_row(
                    host, "SELECT json_group_array(message_uid) FROM (SELECT message_uid, MAX(active=1 OR compacted=1 AND COALESCE(display_kind,'')<>'content_refused') AS shown "
                    "FROM messages WHERE session_id IN (SELECT value FROM json_each(?)) AND message_uid IN (SELECT value FROM json_each(?)) GROUP BY message_uid) WHERE NOT shown",
                    asked, json.dumps(sorted(set().union(*uids.values())))))
                if gone and host.execute("SELECT 1 FROM pragma_table_info('messages') WHERE name='absorbed_message_uids'").fetchone():
                    # Hermes 1.1.0 keeps the own row of a message it joined with another and switches it off at /retry: its words are still shown
                    gone.difference_update(_one_row(
                        host, "SELECT json_group_array(j.value) FROM messages AS m, json_each(m.absorbed_message_uids) AS j WHERE m.session_id IN (SELECT value FROM json_each(?)) "
                        "AND m.absorbed_message_uids IS NOT NULL AND (m.active=1 OR m.compacted=1) AND j.value IN (SELECT value FROM json_each(?))", asked, json.dumps(sorted(gone))))
            return {store_id for store_id, names in uids.items() if names <= gone} if gone else set()
        except Exception as exc:
            _say("which messages were taken back is not known, so a summary may read them", exc)
            return set()

    def _host_compare_stored(self) -> bool:
        """Whether this session got rows from the comparison since the last time this was asked."""
        with _LOCK:
            key = (self._store.db_identity, self._session_id)
            found = key in _STORED
            _STORED.discard(key)
            return found

    def _compare_host_session(self) -> None:
        """At the start of a session's engine, before its first list: the rows of this session that no list will bring."""
        try:
            if self._bypasses_lcm_context_management() or not self._session_id:
                return
            path = self._state_db_path()
            if not path.exists():
                return
            conn, key = self._store.connection, "host_compared:" + _tag(path)
            with closing(_open(path, timeout=0.2)) as host:  # the person waits here
                if not _readable(host):
                    return
                state, newest = _read_state(conn, key), _newest(host)
                if state is None or not self._host_compare_on():  # what comes while nothing is compared is not taken in afterwards
                    stored = conn.execute("SELECT COALESCE(MAX(store_id),0) FROM messages").fetchone()[0]
                    self._store.write_metadata_json([key], json.dumps({"begin": newest, "through": newest, "stored": stored, "open": {}}, sort_keys=True))
                    return
                state, info = _put_back(state, newest), _session(host, self._session_id)
                if info and not _passed_over(info, self._config, lambda: [self._session_platform]):
                    after = min(state["through"], state["open"].get(self._session_id, 2**63) - 1)
                    rows, _again = _missing(host, conn, path, info, after, state["begin"], lambda: False)
                    if rows:
                        _store_rows(self, path, info, rows)
        except Exception as exc:
            _say("not possible at the start of a chat", exc)

    def _store_joined_parts(self, messages, indexes, remainders) -> int:
        """Before a list is stored: a row Hermes joined ("a\\n\\nb"), as after ``hermes send`` or a cron copy into an idle chat.
        The parts LCM-X does not have are stored as the rows they are; then nothing of the joined row is new."""
        try:
            names = {idx: [messages[idx].get("message_uid"), *(messages[idx].get("_absorbed_message_uids") or ())] for idx in sorted(indexes)}
            if all(len(uids) < 2 for uids in names.values()) or not self._host_compare_on() or not self._uid_recognition_allowed():
                return 0
            known = self._store.host_uid_bindings_for(
                self._host_uid_lineage_key()[0], {uid for uids in names.values() for uid in uids if _valid_uid(uid)}, _KINDS)
            joined = []
            for idx, uids in names.items():  # only at the front of what is new, so that the order stays
                if known.keys() >= set(uids):
                    continue
                role = messages[idx].get("role")
                if role not in ("user", "assistant") or len(uids) < 2 or not all(map(_valid_uid, uids)) or role == "assistant" and idx in remainders:
                    break
                joined.append((messages[idx], uids))
            if not joined:
                return 0
            path, take = self._state_db_path(), {}
            with closing(_open(path)) as host:
                if not _readable(host) or not (info := _session(host, self._session_id)):
                    return 0
                rows = {row["message_uid"]: row for row in host.execute(
                    "SELECT * FROM messages WHERE session_id=? AND message_uid IN (SELECT value FROM json_each(?)) ORDER BY id DESC",
                    (self._session_id, json.dumps(sorted({uid for _row, uids in joined for uid in uids}))))}
            for message, uids in joined:
                if any(uid not in rows for uid in uids if uid not in known) or message["role"] == "user" and not _joined_of(message, [rows.get(uid) for uid in uids]):
                    break
                take.update({uid: rows[uid] for uid in uids if uid not in known})
            if take:
                _store_rows(self, path, info, list(take.values()))
            return len(take)
        except Exception as exc:
            _say("the parts of a joined message could not be stored one by one", exc)
            return 0

    def _store_sent_meanwhile(self, messages) -> None:
        """Before the list of a stopped turn is stored: what ``hermes send`` or a cron job wrote into the chat while the turn
        ran is not in that list. It goes in between the rows of the turn, where Hermes has it, or the comparison would put it
        behind them. Not between a call and its results: they stay together."""
        try:
            if not self._host_compare_on() or not self._uid_recognition_allowed():
                return
            path, conn, places = self._state_db_path(), self._store.connection, {}
            for at, message in enumerate(messages):
                for uid in (message.get("message_uid"), *(message.get("_absorbed_message_uids") or ())):
                    places.setdefault(uid, at)
            state, lineage = _read_state(conn, "host_compared:" + _tag(path)), self._host_uid_lineage_key()[0]
            if state is None or not lineage:
                return
            with closing(_open(path)) as host:
                if not _readable(host) or not (info := _session(host, self._session_id)) or _passed_over(info, self._config, lambda: [self._session_platform]):
                    return
                rows = sorted(_one_row(
                    host, "SELECT json_group_array(json_array(id, message_uid)) FROM (SELECT id, message_uid FROM messages WHERE session_id=? AND id>? "
                    "AND role IN ('user','assistant','tool') AND NOT COALESCE(_compressed_summary,0) ORDER BY id DESC LIMIT ?)", self._session_id, state["begin"], _FEW), reverse=True)
                known = _known(conn, lineage, {uid for _id, uid in rows if _valid_uid(uid)})
                new = list(takewhile(lambda row: _valid_uid(row[1]) and row[1] not in known, rows))[::-1]
                sent, before = [], []
                for row_id, uid in new if len(new) < _FEW else ():
                    if uid not in places:
                        sent.append(row_id)
                    elif sent:
                        before += [(places[uid], sent)] if messages[places[uid]].get("role") != "tool" else []
                        sent = []
                taken = [(at, host.execute("SELECT * FROM messages WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id", (json.dumps(ids),)).fetchall())
                         for at, ids in before]
            for at, found in taken:
                self.ingest(messages[:at])
                _store_rows(self, path, info, found)
        except Exception as exc:
            _say("what was sent into a stopped turn could not be stored before it", exc)

    def _enqueue_host_compare(self, *, left="") -> None:
        """Compare off the turn. ``left``: a session whose turn was cut, so that no list may follow."""
        try:
            path = self._state_db_path()
            if not self._host_compare_on() or self._bypasses_lcm_context_management() or not self._session_id or not path.exists():
                return
            config, home, db_path = copy.deepcopy(self._config), self._hermes_home, str(self._db_path.resolve())
            config.database_path = db_path
            key, cls = (self._store.db_identity, home), type(self)
            args = (config, home, db_path, str(path), self.context_length)
            if left:
                with _LOCK:
                    _LEFT.setdefault(key, set()).add(left)

            def run():
                with _LOCK:
                    sessions = _LEFT.pop(key, set())
                try:
                    _compare_all(cls, *args, sessions)
                except Exception as exc:
                    with _LOCK:
                        _LEFT.setdefault(key, set()).update(sessions)
                    _say("failed after a turn", exc)
            _HOST_ROW_RECOVERY_SCHEDULER.schedule(tuple("host-compare:" + hashlib.sha256(str(k).encode()).hexdigest()[:16] for k in key), run)
        except Exception as exc:
            _say("could not be started", exc)
