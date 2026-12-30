"""Off-turn, forward-only recovery of complete failed host turns (#2042)."""
import copy
import hashlib
import json
import logging
import sqlite3
import threading
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from .db_bootstrap import writer_connection
from .engine_registry import live_bound_session_ids
from .host_row_recovery import _valid_suffix
from .host_uid import _is_fork_child, _valid_uid, host_message_uid_mode
from .sqlite_util import _temporary_sqlite_busy_timeout
from .ingest_protection import protect_messages_for_ingest
from .maintenance_scheduler import _HOST_ROW_RECOVERY_SCHEDULER
from .message_analysis import _tool_call_id, _tool_result_names
from .message_content import canonical_value
from .session_patterns import build_session_match_keys, compile_session_patterns, matches_session_pattern
from .tokens import _get_encoder, count_message_tokens

logger = logging.getLogger(__name__)
_now = time.time
_LOCK = threading.Lock()
_SEEN, _MARKERS = {}, {}
_CUT_RETRIES = {}
_COUNTS = Counter()


def unended_catchup_counts():
    with _LOCK:
        return dict(_COUNTS)


def _count(reason, n=1):
    with _LOCK:
        _COUNTS[reason] += n


def _complete_groups(messages):
    pending = set()
    for row in messages:
        if row.get('role') in ('user', 'assistant'):
            if pending:
                return False
            pending = {_tool_call_id(call) for call in row.get('tool_calls') or ()}
        elif row.get('role') == 'tool':
            cid = row.get('tool_call_id')
            if cid not in pending:
                return False
            pending.remove(cid)
    return not pending


def _fingerprint(conn, sid, archived, revision):
    return tuple(conn.execute(f"""SELECT count(CASE WHEN active=1 THEN 1 END),
        max(CASE WHEN active=1 THEN id END),
        max(CASE WHEN active=1 AND role NOT IN ('session_meta','system') THEN id END),
        sum(CASE WHEN active<>1 OR active IS NULL OR ({archived}) THEN 1 ELSE 0 END),
        (SELECT {revision} FROM sessions WHERE id=?) FROM messages WHERE session_id=?""", (sid, sid)).fetchone())


def _store_candidate(engine_cls, config, home, db_path, row, messages, window):
    if str(db_path) != ':memory:' and not Path(db_path).is_file():
        return False
    det = engine_cls(config=copy.deepcopy(config), hermes_home=home)
    det._discard_prepared_leaves = lambda: None
    try:
        store = det._store
        if Path(store.db_path).resolve() != Path(db_path):
            return _count('store_mismatch')
        sid, conv = row['id'], row.get('session_key') or row['id']
        det._session_id, det._conversation_id = sid, conv
        det._hermes_home, det._session_platform = home, row.get('source') or ''
        if any(det._matches_ignore_message_patterns(m) for m in messages):
            return _count('ignored_in_suffix')
        uids = det._host_uid_capture(messages, messages, 0, 0, None, (), session_id=sid, store=store)
        lineage = None
        if uids is not None:
            uids['conversation_id'] = conv
            lineage = det._host_uid_lineage_key(sid, hermes_home=home, store=store)[0]
        names = _tool_result_names(messages)
        protected = protect_messages_for_ingest(messages, config=det._config, hermes_home=home, session_id=sid,
            tool_name_hints=[names.get(i, '') for i in range(len(messages))], context_window_tokens=window)
        with store.atomic(immediate=True):
            if store.has_session_messages(sid):
                return _count('raced')
            ids = store._append_protected_batch(sid, protected, [count_message_tokens(m) for m in protected],
                source=det._session_platform, conversation_id=conv, metadata_messages=messages,
                metadata_factory=lambda msg, store_id: det._real_user_scaffold_metadata_rows(msg, store_id, bound=False)
                + [(f'unended_turn_recovered:{store_id}', json.dumps({'version': 1, 'issue': 2042}, sort_keys=True))])
            if lineage is not None:
                det._host_uid_shadow(uids, dict(enumerate(ids)), store=store, hermes_home=home)
        _count('recovered_candidates')
        _count('recovered_rows', len(ids))
        logger.info('LCM unended catch-up stored: candidate=%s rows=%d roles=%s',
                    hashlib.sha256(sid.encode()).hexdigest()[:12], len(ids), dict(Counter(m['role'] for m in messages)))
        return True
    finally:
        det._close_storage()


def _catch_up(engine_cls, config, home, db_path, state_path, bound, platform, window, handle, profile, bind_time,
              *, marker_home=None):
    try:
        if db_path != ':memory:' and not Path(db_path).is_file():
            return
        with closing(writer_connection(db_path, timeout=1.0)) as store, closing(sqlite3.connect(
                Path(state_path).resolve().as_uri() + '?mode=ro', uri=True, timeout=1.0)) as host:
            marker_home = home if marker_home is None else marker_home
            marker_key = 'unended_catchup_since:' + hashlib.sha256(marker_home.encode()).hexdigest()[:16]
            key = (str(Path(db_path).resolve()), marker_home)
            with _LOCK:
                since = _MARKERS.get(key)
            if since is None:  # idempotent write and read outside _LOCK, which the session-start enqueue also takes
                store.execute('INSERT OR IGNORE INTO metadata(key,value) VALUES (?,?)', (marker_key, str(bind_time)))
                store.commit()
                value = float(store.execute('SELECT value FROM metadata WHERE key=?', (marker_key,)).fetchone()[0])
                with _LOCK:
                    since = _MARKERS.setdefault(key, value)
            sc = {r[1] for r in host.execute('PRAGMA table_info(sessions)')}
            mc = {r[1] for r in host.execute('PRAGMA table_info(messages)')}
            if not {'id', 'source', 'parent_session_id', 'started_at', 'ended_at', 'end_reason', 'model_config'} <= sc or not {
                    'id', 'session_id', 'role', 'display_kind', 'active', 'timestamp'} <= mc:
                return _count('missing_columns')
            archived = ' OR '.join(f'COALESCE({c},0)<>0' for c in ('compacted', '_compressed_summary') if c in mc) or '0'
            revision = 'transcript_revision' if 'transcript_revision' in sc else 'NULL'
            profile_filter = 'AND COALESCE(s.profile_name,?)=?' if 'profile_name' in sc else ''
            host.row_factory = sqlite3.Row
            candidates = host.execute(f"""SELECT s.*, b.id AS boundary_id FROM sessions s JOIN messages b ON b.id=(
                SELECT max(id) FROM messages WHERE session_id=s.id AND active=1 AND role NOT IN ('session_meta','system'))
                WHERE s.parent_session_id IS NULL AND COALESCE(s.source,'')<>'subagent'
                AND COALESCE(s.end_reason,'')<>'compression' AND s.id<>? {profile_filter}
                AND NOT EXISTS (SELECT 1 FROM messages WHERE session_id=s.id AND ({archived}))
                AND b.display_kind='failed_turn' AND b.timestamp>=? AND b.timestamp>=? AND b.timestamp<=?
                ORDER BY b.timestamp DESC, b.id DESC LIMIT 64""",
                (bound, *((profile, profile) if profile_filter else ()), since, _now()-7*86400, _now()-600)).fetchall()
            patterns = [compile_session_patterns(config.ignore_session_patterns), compile_session_patterns(config.stateless_session_patterns)]
            stored = 0
            for raw in candidates:
                try:  # one candidate's failure is counted and never stops the job
                    row, reason = dict(raw), None
                    sid = row['id']
                    _count('candidates')
                    if store.execute('SELECT 1 FROM messages WHERE session_id=? LIMIT 1', (sid,)).fetchone():
                        reason = 'existing_rows'
                    elif _is_fork_child(row):
                        reason = 'fork_child'
                    elif any(matches_session_pattern(build_session_match_keys(sid, platform=pf), p)
                             for pf in {platform, row.get('source') or platform} for p in patterns):
                        reason = 'session_filtered'
                    elif sid in live_bound_session_ids():
                        reason = 'live_bound'
                    if reason:
                        _count(reason)
                        continue
                    f1 = _fingerprint(host, sid, archived, revision)
                    messages = canonical_value(handle.get_messages_as_conversation(sid))
                    if any(m.get('role') in ('session_meta', 'system') for m in messages):
                        _count('non_turn_role')
                    elif (f1 != _fingerprint(host, sid, archived, revision) or f1[3] or f1[2] != row['boundary_id']
                            or len(messages) != f1[0] or not messages or messages[-1].get('display_kind') != 'failed_turn'):
                        _count('generation_changed')
                    elif not _valid_suffix(messages, 0) or len(messages)>500 or messages[-1].get('role') != 'assistant':
                        _count('suffix_rejected')
                    elif not _complete_groups(messages):
                        _count('incomplete_tool_group')
                    else:
                        stored += bool(_store_candidate(engine_cls, config, home, db_path, row, messages, window))
                        if stored >= 16:
                            break
                except Exception:
                    _count('worker_error')
                    logger.debug('LCM unended catch-up candidate failed', exc_info=True)
    except Exception:
        _count('worker_error')
        logger.debug('LCM unended catch-up unavailable', exc_info=True)


class UnendedCatchupMixin:
    def _recover_cut_turn(self, conversation):
        """#3805. Check this route's preceding binding before bind_session replaces it."""
        try:
            if (not conversation or not self._session_id or self._bypasses_lcm_context_management()
                    or self._config.allow_shared_database):
                return
            state = self._lifecycle.get_by_conversation(conversation)
            if not state or not (sid := state.current_session_id or state.last_finalized_session_id):
                return
            key = (self._store.db_identity, self._hermes_home, self._session_platform, conversation)
            with _LOCK:
                retry = _CUT_RETRIES.pop(key, None)
            if retry and retry != sid:
                self._recover_cut_session(retry, conversation)
            self._recover_cut_session(sid, conversation, None if retry == sid else key)
        except Exception as exc:
            logger.debug("LCM could not check a cut turn (%s)", type(exc).__name__)

    def _recover_cut_session(self, sid, conversation, retry_key=None):
        try:
            if sid == self._session_id or not (path := self._state_db_path()).is_file():
                return  # A continuing session brings its own active rows, including joined questions.
            keys = build_session_match_keys(sid, platform=self._session_platform)
            if any(matches_session_pattern(keys, p) for p in (
                    self._compiled_ignore_session_patterns, self._compiled_stateless_session_patterns)):
                return
            deadline = time.monotonic() + 0.200
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=0)) as host:
                host.set_progress_handler(lambda: int(time.monotonic() >= deadline), 500)
                host.row_factory = sqlite3.Row
                host.execute('BEGIN')
                info = host.execute('SELECT * FROM sessions WHERE id=? AND session_key=? AND source=?',
                                    (sid, conversation, self._session_platform)).fetchone()
                if not info or info['end_reason'] == 'compression' or not host.execute(
                        "SELECT 1 FROM sessions WHERE id=? AND session_key=? AND source=?",
                        (self._session_id, conversation, self._session_platform)).fetchone():
                    return

                def answered(row):
                    # Stop and restart can both leave an assistant notice between unanswered questions.
                    return (row and row['role'] == 'assistant' and not row['tool_calls'] and row['content']
                            and row['display_kind'] != 'failed_turn' and not row['content'].startswith((
                                'Operation interrupted:', 'Gateway restarting:', 'Gateway shutting down:',
                                'Your request was not processed.', 'Hermes restarted before it finished')))

                active = "FROM messages WHERE session_id=? AND active=1 AND role IN ('user','assistant','tool') "
                edge = "SELECT role, content, tool_calls, display_kind " + active
                if answered(host.execute(edge + "ORDER BY id DESC LIMIT 1", (sid,)).fetchone()):
                    return
                questions = host.execute(
                    "SELECT id " + active + "AND role='user' ORDER BY id DESC LIMIT 400", (sid,))
                start = None
                for (start,) in questions:
                    previous = host.execute(edge + "AND id<? ORDER BY id DESC LIMIT 1", (sid, start)).fetchone()
                    if not previous or answered(previous):
                        break
                if start is None:
                    return
                lineage = None
                if host_message_uid_mode() != 'off':
                    lineage = self._host_uid_lineage_key(sid, host=host)[0]
                    if not lineage:
                        return
                tail = []
                try:
                    tail.extend(map(dict, host.execute(
                        "SELECT role, content, timestamp, message_uid, tool_calls, tool_name, tool_call_id, "
                        "compacted, display_kind, _compressed_summary " + active + "AND id>=? ORDER BY id LIMIT 400",
                        (sid, start))))
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_INTERRUPT:
                        raise
            if any(r['compacted'] or r['_compressed_summary'] or not _valid_uid(r['message_uid'])
                   or r['display_kind'] == 'content_refused' for r in tail):
                return
            if len({r['message_uid'] for r in tail}) != len(tail):
                return
            # /resume reconstructs crash notices without their UID or time. Normal ingest owns them.
            tail = [r for r in tail if not (r['role'] == 'assistant' and r['display_kind'] == 'failed_turn'
                    and (r['content'] or '').startswith(('An earlier request in this chat was interrupted',
                                                         'Hermes restarted before it finished')))]
            for row in tail:
                if row['tool_calls']:
                    row['tool_calls'] = json.loads(row['tool_calls'])
                if (row['content'] or '').startswith('\x00json:'):
                    row['content'] = json.loads(row['content'][6:])
            if not _complete_groups(tail):
                # A crash inside a tool can leave the final group unfinished. Keep the complete rounds before it.
                last_call = max((i for i, row in enumerate(tail) if row['tool_calls']), default=0)
                tail = tail[:last_call]
            if (not tail or not _complete_groups(tail)
                    or any(self._matches_ignore_message_patterns(row) for row in tail)):
                return
            try:
                self._append_cut_suffix(sid, conversation, tail, previous, lineage)
            except sqlite3.OperationalError as exc:
                if retry_key and exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                    # Remember only the binding. A later /undo must still win on the one retry.
                    with _LOCK:
                        _CUT_RETRIES[retry_key] = sid
                raise
        except Exception as exc:
            logger.debug("LCM could not recover a cut turn (%s)", type(exc).__name__)

    def _append_cut_suffix(self, sid, conversation, tail, previous, lineage):
        store = self._store
        stored = store.get_session_tail(sid, limit=len(tail) + 1)
        if any(row['conversation_id'] != conversation for row in stored):
            return
        bound = store.host_uid_bindings_for(lineage, [r['message_uid'] for r in tail]) if lineage else {}

        # Hermes rewrites the question as an objective when it compacts mid-turn. The final complete
        # tool round still names its place. Check its contents too, even when shadow has a binding.
        def same(row, old):
            return self._host_uid_says_the_same(row, old) and (
                (old['store_id'], 'canonical') in bound.get(row['message_uid'], ())
                or old.get('observed_at') == row['timestamp'])

        n = next((i + 1 for i, row in enumerate(tail) if stored and same(row, stored[-1])), 0)
        if n == len(tail):
            return
        if stored and not n:
            # Logical order is Hermes' row order. A replayed question's timestamp can predate the last reply.
            if not previous or previous['role'] != 'assistant' or previous['tool_calls']:
                return
            if not self._host_uid_says_the_same(dict(previous), stored[-1]):
                return
        if bound:
            known = store.get_batch([i for hits in bound.values() for i, _ in hits])
            if any(self._host_uid_says_the_same(r, known[i]) for r in tail[n:]
                   for i, _ in bound.get(r['message_uid'], ()) if i in known):
                return
        if not _complete_groups(tail[:n]):
            return
        missing = tail[n:]
        names = _tool_result_names(missing)
        _get_encoder()  # Keep the first tokenizer wait outside both write locks (#2158).
        with store._write_lock, _temporary_sqlite_busy_timeout([store.connection], 1000), store.atomic(immediate=True):
            if store.get_session_tail(sid, limit=1) != stored[-1:]:
                return
            # Protection can create payload files. Claim the write and verify the tail first.
            protected = protect_messages_for_ingest(
                missing, config=self._config, hermes_home=self._hermes_home, session_id=sid,
                tool_name_hints=[names.get(i, '') for i in range(len(missing))],
                context_window_tokens=self.context_length)
            tokens = [count_message_tokens(m) for m in protected]
            ids = store._append_protected_batch(
                sid, protected, tokens, source=self._session_platform, conversation_id=conversation,
                metadata_messages=missing, metadata_factory=lambda m, i: self._real_user_scaffold_metadata_rows(
                    m, i, bound=False))
            if lineage:
                store.add_host_uid_bindings(lineage, [(i, m['message_uid'], 'version' if m['message_uid'] in bound
                                                      else 'canonical', 'cut_turn')
                                                      for i, m in zip(ids, missing)])

    def _enqueue_unended_catchup(self, session_id, kwargs):
        try:
            if (not self._config.host_row_recovery_enabled or kwargs.get('boundary_reason')
                    or not self._session_id or not self._conversation_id or self._session_id != session_id
                    or self._session_ignored or self._session_stateless or self.side_channel_active
                    or self._thread_context_stateless() or self._thread_context_has_auxiliary_session(self._session_id)
                    or getattr(self, '_host_session_db', None) is None):
                return
            marker_home, now = str(Path(self._hermes_home).resolve()), _now()
            # Keep the existing activation marker and cadence for empty-home engines.
            home = marker_home if self._hermes_home else self._hermes_home
            key = (self._store.db_identity, marker_home)
            with _LOCK:
                if now - _SEEN.get(key, float('-inf')) < 600:
                    return
                config = copy.deepcopy(self._config)
                config.database_path = db_path = str(self._db_path.resolve())
                args = (type(self), config, home, db_path, str(self._state_db_path()), session_id,
                        self._session_platform, self.context_length, self._host_session_db, self._entity_profile_key(db_path), now)
                scheduler_key = tuple('unended-catchup:' + hashlib.sha256(k.encode()).hexdigest()[:16] for k in key)
                group = getattr(self, '_unload_group', None)
                if group is not None and hasattr(group, 'schedule_host_recovery'):
                    scheduled = group.schedule_host_recovery(
                        _HOST_ROW_RECOVERY_SCHEDULER,
                        scheduler_key,
                        lambda: _catch_up(*args, marker_home=marker_home),
                    )
                else:
                    scheduled = _HOST_ROW_RECOVERY_SCHEDULER.schedule(
                        scheduler_key,
                        lambda: _catch_up(*args, marker_home=marker_home),
                    )
                if scheduled:
                    _SEEN[key] = now
        except Exception:
            logger.debug('LCM unended catch-up enqueue unavailable')
