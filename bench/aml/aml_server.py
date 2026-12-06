#!/usr/bin/env python3
"""Loopback-only AML gateway; retrieval/ingestion are the OmniMemEval adapter's.

Each operation runs in a killable subprocess. Adds publish a complete generation
(LCM-X data plus replay ledger) atomically; interrupted generations stay private.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
try:  # Windows: fcntl is POSIX-only; guarded so import succeeds there (#3178).
    import fcntl
except ModuleNotFoundError:
    fcntl = None
from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
import uuid
from unittest.mock import patch

MAX_BYTES = 30 * 1024 * 1024
MAX_SECONDS = 1800
CODING_TOP_K = 10
CODING_ITEM_CHARS = 4000
CODING_TOTAL_CHARS = 40000


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


class APIError(Exception):
    def __init__(self, status, reason, degraded_reasons=None):
        self.status, self.reason = status, reason
        self.degraded_reasons = degraded_reasons  # receipts show these only with AML_ITEM_FIELDS=v2


def authenticated(headers, token):
    """Always use constant-time comparison, including the missing-key case."""
    candidates = list(headers.get_all('X-Api-Key', []))
    for authorization in headers.get_all('Authorization', []):
        parts = authorization.split(None, 1)
        if len(parts) == 2 and parts[0].lower() in ('token', 'bearer'):
            candidates.append(parts[1])
    matched = False
    expected = token.encode('utf-8')
    for candidate in candidates or ['']:
        matched |= hmac.compare_digest(candidate.encode('utf-8'), expected)
    return bool(token) and matched


def validate(body, operation):
    if not isinstance(body, dict):
        raise APIError(422, 'body must be a JSON object')
    fields = ['user_id', 'request_id', 'session_id'] if operation == 'add' else ['user_id', 'query']
    for field in fields:
        if not isinstance(body.get(field), str) or not body[field].strip():
            raise APIError(422, field + ' must be a non-empty string')
    if operation == 'add':
        messages = body.get('messages')
        if not isinstance(messages, list) or not messages:
            raise APIError(422, 'messages must be a non-empty array')
        rows = []
        for message in messages:
            if (not isinstance(message, dict)
                    or message.get('role') not in ('user', 'assistant')
                    or not isinstance(message.get('content'), str)):
                raise APIError(422, 'messages require role user|assistant and string content')
            row = {'role': message['role'], 'content': message['content']}
            if 'timestamp' in message:
                stamp = message['timestamp']
                if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
                    raise APIError(422, 'timestamp must be finite Unix milliseconds')
                try:
                    row['chat_time'] = datetime.fromtimestamp(stamp / 1000, timezone.utc).isoformat()
                except (ValueError, OverflowError, OSError):
                    raise APIError(422, 'timestamp is out of range') from None
            rows.append(row)
        return dict(request_id=body['request_id'], user_id=body['user_id'],
                    session_id=body['session_id'], messages=rows)
    top_k = body.get('top_k', 100)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise APIError(422, 'top_k must be a positive integer')
    options = body.get('options', [])
    if not isinstance(options, list) or any(not isinstance(item, str) for item in options):
        raise APIError(422, 'options must be an array of strings')
    return dict(user_id=body['user_id'], query=body['query'],
                top_k=min(top_k, 100), options=options)


def ranked_lines(text, top_k):
    return list(dict.fromkeys(line for line in text.splitlines() if line.strip()))[:min(top_k, 100)]


def search_response(text, user_key, top_k):
    # The adapter collapses stored newlines and emits one line per ranked hit.
    # It does not expose original scores/IDs: provide stable content IDs and
    # monotone rank scores without modifying its retrieval/reranking behavior.
    lines = ranked_lines(text, top_k)
    result = {'data': [dict(id=digest(user_key + '\0' + line), content=line,
                            score=1.0 / (rank + 1)) for rank, line in enumerate(lines)]}
    if len(encoded(result)) > MAX_BYTES:
        raise APIError(413, 'search response exceeds 30 MiB')
    return result


_TIME_PREFIX = re.compile(r'\[([^\]\n]+)\] ')


def created_at(stamp):
    """ISO 8601 UTC for a timezone-aware time, else None (naive or free-text times are never guessed)."""
    try:
        parsed = datetime.fromisoformat(stamp.strip().replace('Z', '+00:00'))
        if parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')
    except (ValueError, OverflowError):  # unparseable, or past datetime's bounds in UTC
        return None


def with_item_fields(result):
    """AML_ITEM_FIELDS=v2: each item also carries text (a copy of content) and, when the line
    starts with the adapter's bracketed time prefix, created_at. Other AML fields are unchanged."""
    for row in result['data']:
        row['text'] = row['content']
        match = _TIME_PREFIX.match(row['content'])
        stamp = created_at(match.group(1)) if match else None
        if stamp:
            row['created_at'] = stamp
    if len(encoded(result)) > MAX_BYTES:
        raise APIError(413, 'search response exceeds 30 MiB')
    return result


def coding_search_response(text, user_key, top_k):
    rows, total = [], 0
    for rank, line in enumerate(ranked_lines(text, min(top_k, CODING_TOP_K))):
        content = line[:CODING_ITEM_CHARS]
        if rows and total + len(content) > CODING_TOTAL_CHARS:
            break
        rows.append(dict(id=digest(user_key + '\0' + line), content=content, score=1.0 / (rank + 1)))
        total += len(content)
    return {'data': rows}


CODING_ITEM_MAX_CHARS = 10240   # grow up to a whole 10,000-char stored row plus its header
CODING_SNAP_CHARS = 200         # how far a window edge may move to land on a line break
# FTS message snippets wrap each match as >>>term<<< (store snippet()); summary snippets are plain
# summary text. Only a whole pair on one line is a marker; a bare >>> or <<< is code and stays.
_FTS_MARK = re.compile(r'>>>(\S(?:[^\n<>]{0,198}\S)?)<<<')
_CODING_WORD = re.compile(r'\w+')
_CODING_TERM = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.:/\\-]*[A-Za-z0-9_]')
_CODING_STOPWORDS = frozenset(
    'the and for with that this from into when then than have has had was were are not but '
    'you your our its can how what why which where there their them they will would should '
    'could does did done about after before over under also just only some any all'.split())


def coding_hits(client, query, user_key, top_k):
    """Observe the adapter's actual search, including recall order and stored rows.

    Workers run one request at a time, so the temporary recall observer cannot
    cross requests. The adapter still owns every retrieval argument and store.
    """
    import hermes_lcm.tools as tools
    payload, stored = {}, {}
    recall, opened = tools.lcm_recall, client._open

    def observe(*args, **kwargs):
        result = recall(*args, **kwargs)
        payload.update(json.loads(result))
        return result

    def open_store(*args):
        config, store, dag, vectors = opened(*args)
        get_batch = store.get_batch

        def rows(ids):
            result = get_batch(ids)
            stored.update(result)
            return result

        store.get_batch = rows
        return config, store, dag, vectors

    with patch.object(tools, 'lcm_recall', observe), patch.object(client, '_open', open_store):
        client.search(query, user_key, top_k)
    sessions = client._load_sessions(user_key)
    hits = []
    for hit in payload.get('hits', [])[:top_k]:
        summary = hit.get('kind') == 'summary'
        row = {} if summary else stored.get(hit.get('store_id'), {})
        content = str(row.get('content') or hit.get('snippet') or '')
        if not row.get('content') and not summary:
            content = _FTS_MARK.sub(r'\1', content)
        if not content.strip():
            continue
        session = sessions.get(str(hit.get('session_id'))) or {}
        chunk = hit.get('chunk_span') or {}
        start, end = chunk.get('char_start'), chunk.get('char_end')
        span = (start, end) if (isinstance(start, int) and isinstance(end, int)
                                and 0 <= start < end <= len(content)) else None
        stored_id = f"summary:{hit['node_id']}" if summary and hit.get('node_id') is not None else row.get('store_id')
        marks = [] if summary else _FTS_MARK.findall(str(hit.get('snippet') or ''))
        hits.append(dict(content=content, stored_id=stored_id, marks=marks,
                         role=row.get('role'), summary=summary, span=span,
                         event_time=hit.get('event_time') or session.get('time'),
                         trajectory=session.get('order')))
    return hits


def _coding_header(hit):
    label = 'session summary' if hit['summary'] else (hit.get('role') or 'message')
    if hit.get('trajectory'):
        label += f" (trajectory {hit['trajectory']})"
    return (f"[{hit['event_time']}] " if hit.get('event_time') else '') + label


def query_span(content, query, width, strict=True):
    """Densest width-char span of distinct query terms in content, or None.

    strict keeps ASCII identifiers of 3+ chars; the relaxed pass (a fallback before
    the row prefix) keeps any Unicode word, so short or non-ASCII matches still count."""
    found = _CODING_TERM.findall(query) if strict else _CODING_WORD.findall(query)
    terms = sorted({term.lower() for term in found
                    if (3 if strict else 1) <= len(term) <= width and term.lower() not in _CODING_STOPWORDS})
    lowered = content.lower()
    occurrences = []
    for index, term in enumerate(terms):
        if strict:  # identifiers may sit inside longer names (parse in parse_rows)
            position = lowered.find(term)
            while position != -1 and len(occurrences) < 20000:
                occurrences.append((position, position + len(term), index))
                position = lowered.find(term, position + 1)
        else:  # short words count only as whole tokens (id, not the id in valid)
            for match in re.finditer(r'(?<!\w)' + re.escape(term) + r'(?!\w)', lowered):
                if len(occurrences) >= 20000:
                    break
                occurrences.append((match.start(), match.end(), index))
    occurrences.sort()
    counts, weight, best, left = {}, 0, None, 0
    for right, (_start, end, term) in enumerate(occurrences):
        counts[term] = counts.get(term, 0) + 1
        weight += len(terms[term]) if counts[term] == 1 else 0
        while end - occurrences[left][0] > width:
            gone = occurrences[left][2]
            counts[gone] -= 1
            weight -= len(terms[gone]) if counts[gone] == 0 else 0
            left += 1
        if best is None or weight > best[0]:
            best = (weight, occurrences[left][0], max(e for _s, e, _t in occurrences[left:right + 1]))
    return best and best[1:]


def coding_excerpt(hit, query, budget):
    """Render one hit in at most budget chars: provenance header, then verbatim text,
    windowed around LCM-X's matched chunk (else the densest query terms) when long."""
    header, content = _coding_header(hit), hit['content']
    if len(header) + 1 + len(content) <= budget:
        return header + '\n' + content
    before_max = f'[... {len(content)} earlier chars omitted]\n'
    after_max = f'\n[... {len(content)} later chars omitted]'
    width = max(1, budget - len(header) - 1 - len(before_max) - len(after_max))
    # LCM-X's matched chunk, then query identifiers, then the FTS-marked terms of the
    # hit's own snippet, then any query word; the row prefix only when none is found.
    span = (hit.get('span') or query_span(content, query, width)
            or query_span(content, ' '.join(hit.get('marks') or ()), width, strict=False)
            or query_span(content, query, width, strict=False) or (0, 0))
    start = (span[0] + span[1] - width) // 2
    start = max(0, min(start, len(content) - width))
    end = start + width
    if start > 0:
        newline = content.find('\n', start, min(span[0], start + CODING_SNAP_CHARS))
        start = newline + 1 if newline != -1 else start
    if end < len(content):
        newline = content.rfind('\n', max(span[1], end - CODING_SNAP_CHARS), end)
        end = newline if newline > start else end
    text = content[start:end]
    if start:
        text = f'[... {start} earlier chars omitted]\n' + text
    if end < len(content):
        text += f'\n[... {len(content) - end} later chars omitted]'
    return header + '\n' + text


def v2_search_response(hits, user_key, top_k, query=''):
    """At most min(top_k, 10) hits and 40,000 content chars, in LCM-X rank order."""
    chosen, seen = [], set()
    for hit in hits:
        stored_key = str(hit['stored_id']) if hit.get('stored_id') is not None else hit['content']
        key = digest(user_key + '\0' + stored_key)
        if key not in seen:
            seen.add(key)
            chosen.append((key, hit, len(_coding_header(hit)) + 1 + len(hit['content'])))
        if len(chosen) >= min(top_k, CODING_TOP_K):
            break
    shares, total = [], 0
    for _key, _hit, size in chosen:
        share = min(size, CODING_ITEM_CHARS)
        if shares and total + share > CODING_TOTAL_CHARS:
            break
        shares.append(share)
        total += share
    spare = CODING_TOTAL_CHARS - total
    for index, (_key, _hit, size) in enumerate(chosen[:len(shares)]):
        grow = max(0, min(spare, min(size, CODING_ITEM_MAX_CHARS) - shares[index]))
        shares[index] += grow
        spare -= grow
    return {'data': [dict(id=key, content=coding_excerpt(hit, query, share), score=1.0 / (rank + 1))
                     for rank, ((key, hit, _size), share) in enumerate(zip(chosen, shares))]}


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(path):
    for folder, _, names in os.walk(path, topdown=False):
        for name in names:
            with open(Path(folder) / name, 'rb') as handle:
                os.fsync(handle.fileno())
        fsync_dir(folder)


def ledger_response(directory, request_key):
    ledger = directory / 'aml-seen.sqlite3'
    if not ledger.exists():
        return None
    with contextlib.closing(sqlite3.connect(f'{ledger.as_uri()}?mode=ro', uri=True)) as db:
        row = db.execute('SELECT response FROM seen WHERE request_id=?', (request_key,)).fetchone()
    return json.loads(row[0]) if row else None


@contextlib.contextmanager
def user_lock(root, user_key):
    locks = root / '.locks'
    locks.mkdir(exist_ok=True)
    with open(locks / (user_key + '.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def prune_generations(root):
    # Workers create their lock files before staging. Wait for existing orphans
    # before cleaning their private work or inspecting active generations.
    with contextlib.ExitStack() as held:
        for lock in sorted((root / '.locks').glob('*.lock')):
            held.enter_context(user_lock(root, lock.stem))
        for stage in (root / '.staging').glob('*'):
            if stage.is_dir() and not stage.is_symlink():
                shutil.rmtree(stage)
            else:
                stage.unlink()
        for generations in (root / '.generations').glob('*'):
            active = root / generations.name
            base = os.readlink(active) if active.is_symlink() else None
            for generation in generations.iterdir():
                if str(generation.relative_to(root)) != base:
                    shutil.rmtree(generation)


def add_generation(root, body, client_factory):
    """Hold kernel exclusion even if the parent dies while this worker runs."""
    with user_lock(root, digest(body['user_id'])):
        return _add_generation(root, body, client_factory)


def _add_generation(root, body, client_factory):
    user_key, request_key = digest(body['user_id']), digest(body['request_id'])
    active = root / user_key
    base = os.readlink(active) if active.is_symlink() else None
    previous = ledger_response(active, request_key)
    if previous is not None:
        return previous
    stage_root = root / '.staging' / uuid.uuid4().hex
    stage = stage_root / user_key
    stage_root.mkdir(parents=True)
    if active.exists():
        shutil.copytree(active, stage)
    else:
        stage.mkdir()
    client = client_factory(stage_root)
    # Like benchmark users: one store per user; each add is a session. Labels
    # never restrict search. Opaque hashes also avoid _safe() path collisions.
    client.add(body['messages'], user_key, session_id=digest(body['session_id']))
    response = {key: body[key] for key in ('request_id', 'user_id', 'session_id')}
    response = dict(success=True, **response)
    with contextlib.closing(sqlite3.connect(stage / 'aml-seen.sqlite3')) as db, db:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS seen (request_id TEXT PRIMARY KEY, response TEXT NOT NULL)')
        db.execute('INSERT INTO seen VALUES (?, ?)', (request_key, encoded(response).decode('utf-8')))
    fsync_tree(stage)
    generations = root / '.generations' / user_key
    generations.mkdir(parents=True, exist_ok=True)
    fsync_dir(generations.parent)
    destination = generations / stage_root.name
    os.rename(stage, destination)
    fsync_dir(generations)
    fsync_dir(stage_root)
    link = root / ('.publish-' + stage_root.name)
    if (os.readlink(active) if active.is_symlink() else None) != base:
        raise RuntimeError('stale base')
    link.symlink_to(destination.relative_to(root), target_is_directory=True)
    os.replace(link, active)
    fsync_dir(root)
    os.rmdir(stage_root)
    if base:
        shutil.rmtree(root / base, ignore_errors=True)
    return response


def local_network_only():
    """Prevent accidental model downloads/telemetry, even from dependencies."""
    def audit(event, args):
        if event in ('socket.connect', 'socket.connect_ex', 'socket.bind'):
            address = args[1]
            if not isinstance(address, tuple) or address[0] != '127.0.0.1':
                raise PermissionError('only 127.0.0.1 network access is permitted')
        elif event == 'socket.getaddrinfo' and args[0] != '127.0.0.1':
            raise PermissionError('external DNS is disabled')
        elif event in ('socket.sendto', 'socket.sendmsg'):
            raise PermissionError('datagram network access is disabled')
    sys.addaudithook(audit)


def configure_adapter(root):
    # Pin board settings regardless of inherited shell configuration.
    os.environ.update(LCMX_DB_ROOT=str(root), LCMX_CONFIG='fleet',
                      LCMX_EMBED_PROVIDER='fastembed', LCMX_EMBED_MODEL='BAAI/bge-small-en-v1.5',
                      LCMX_CHUNK_POLICY='full', LCMX_DELIVERY='full', LCMX_TOPK_CAP='100',
                      HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1')
    for variable in ('LCMX_EMBED_CACHE', 'LCM_LONGMEMEVAL_EMBED_CACHE', 'LCMX_SEARCH_SCOPE_BIAS'):
        os.environ.pop(variable, None)
    # An inherited LCMX_ADAPTER_VERSION must not change delivery; only AML_ADAPTER_VERSION does.
    os.environ['LCMX_ADAPTER_VERSION'] = adapter_version()
    sys.dont_write_bytecode = True
    omni_repo = os.environ.get('AML_OMNIMEMEVAL_REPO', '')
    if not omni_repo:
        raise RuntimeError('AML_OMNIMEMEVAL_REPO is required')
    OMNI_REPO = Path(omni_repo)
    if not OMNI_REPO.is_dir():
        raise RuntimeError('AML_OMNIMEMEVAL_REPO must be a directory')
    sys.path.insert(0, str(OMNI_REPO / 'scripts'))
    from client_factory.lcmx_client import LcmxClient
    return LcmxClient()


def adapter_version():
    return os.environ.get('AML_ADAPTER_VERSION') or '1'


def prepare_model_cache(root):
    """Keep dependency cache writes inside AML_DB_ROOT; never download a model."""
    cache = root / '.model-cache'
    model = 'models--qdrant--bge-small-en-v1.5-onnx-q'
    if not (cache / model).is_dir():
        source = Path(os.environ.get('AML_EMBED_CACHE_SOURCE', str(Path.home() / '.cache/fastembed')))
        if not (source / model).is_dir():
            raise RuntimeError('offline BGE-small cache missing; downloads are forbidden')
        # Atomic directory publication also makes interrupted startup retryable.
        staging = root / ('.model-copy-' + uuid.uuid4().hex)
        shutil.copytree(source / model, staging / model, symlinks=False)
        os.rename(staging, cache)
    os.environ['LCM_LONGMEMEVAL_FASTEMBED_CACHE'] = str(cache)
    os.environ['FASTEMBED_CACHE_PATH'] = str(cache)


def worker():
    local_network_only()
    payload = json.load(sys.stdin)
    root, body = Path(payload['root']), payload['body']
    item_fields = os.environ.get('AML_ITEM_FIELDS') or 'v1'
    # Suppress third-party prints (which can include user identifiers/content).
    output = os.dup(sys.stdout.fileno())
    with open(os.devnull, 'w') as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
        try:
            if payload['operation'] == 'add':
                result = add_generation(root, body, configure_adapter)
            else:
                user_key = digest(body['user_id'])
                with user_lock(root, user_key):
                    client = configure_adapter(root)
                    if payload['search_mode'] == 'v2':
                        result = v2_search_response(coding_hits(client, body['query'], user_key, body['top_k']),
                                                    user_key, body['top_k'], body['query'])
                    else:
                        response = coding_search_response if payload['search_mode'] == 'coding' else search_response
                        result = response(client.search(body['query'], user_key, body['top_k']),
                                          user_key, body['top_k'])
                    if item_fields == 'v2':
                        result = with_item_fields(result)
            reply = {'status': 200, 'body': result}
        except APIError as error:
            reply = {'status': error.status, 'body': {'detail': {'reason': error.reason}}}
        except Exception:
            reply = {'status': 500, 'body': {'detail': {'reason': 'LCM-X operation failed'}}}
        except SystemExit as notice:
            # The adapter aborts degraded or failed work with SystemExit, which would kill this
            # worker silently. v2 keeps the same 500 reply but returns the notice for the receipt.
            if item_fields != 'v2':
                raise
            reason = notice.code if isinstance(notice.code, str) else 'worker exited'
            reply = {'status': 500, 'body': {'detail': {'reason': 'LCM-X worker failed'}},
                     'degraded_reasons': [reason[:500]]}
    with os.fdopen(output, 'wb') as handle:
        handle.write(encoded(reply))


def run_worker(root, operation, body, deadline, search_mode='textual'):
    env = dict(os.environ)
    env.pop('AML_ADDSEARCH_TOKEN', None)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    if search_mode == 'v2':
        env.update(LCM_LONGMEMEVAL_FASTEMBED_CACHE=str(root / '.model-cache'),
                   FASTEMBED_CACHE_PATH=str(root / '.model-cache'))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise APIError(408, 'request deadline exceeded')
    with subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          env=env) as process:
        try:
            stdout, _ = process.communicate(encoded(dict(root=str(root), operation=operation, body=body,
                                                        search_mode=search_mode)),
                                            timeout=max(0.001, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise APIError(408, 'request deadline exceeded', ['worker deadline exceeded']) from None
    if process.returncode:
        raise APIError(500, 'LCM-X worker failed')
    reply = json.loads(stdout)
    if reply['status'] != 200:
        raise APIError(reply['status'], reply['body']['detail']['reason'], reply.get('degraded_reasons'))
    return reply['body']


class Service:
    def __init__(self, root, token, workers=4, timeout=MAX_SECONDS, runner=run_worker):
        if not token or workers < 1 or not 0 < timeout <= MAX_SECONDS:
            raise ValueError('token, positive worker count and timeout <= 1800 required')
        self.root, self.token = Path(root).resolve(), token
        self.root.mkdir(parents=True, exist_ok=True)
        self.timeout, self.runner = timeout, runner
        self.slots = threading.BoundedSemaphore(workers)
        self._locks, self._guard = {}, threading.Lock()

    def execute(self, operation, body, deadline, slot):
        # Ownership of the already-acquired request slot transfers here.
        try:
            body = validate(body, operation)
            with self._guard:
                lock = self._locks.setdefault(digest(body['user_id']), threading.Lock())
            if not lock.acquire(timeout=max(0, deadline - time.monotonic())):
                raise APIError(408, 'request deadline exceeded')
            try:
                return self.runner(self.root, operation, body, deadline)
            finally:
                lock.release()
        finally:
            slot.release()


class Handler(BaseHTTPRequestHandler):
    # One request per connection avoids keepalive/body framing ambiguities.
    protocol_version = 'HTTP/1.0'
    server_version = 'aml'
    sys_version = ''

    def log_message(self, *_args):
        pass

    def handle_one_request(self):
        self.started = time.monotonic()
        self.deadline = self.started + self.server.service.timeout
        self.original_path = None
        self.metrics = dict(top_k=None, hits=0, response_bytes=0, rows_with_newline=0)
        if self.server.item_fields == 'v2':  # one receipt schema in v2, rejected and health requests included
            self.metrics.update(degraded=False, degraded_reasons=[], adapter_version=int(adapter_version()))
        self.logged, self.user_hash, self.request_hash = False, None, None
        timer = threading.Timer(self.server.service.timeout, self.expire)
        timer.daemon = True
        timer.start()
        self.connection.settimeout(min(30, self.server.service.timeout))
        try:
            super().handle_one_request()
        finally:
            timer.cancel()
            if not self.logged and getattr(self, 'raw_requestline', b''):
                self.receipt(408)

    def expire(self):
        with contextlib.suppress(OSError):
            self.connection.shutdown(socket.SHUT_RDWR)

    def receipt(self, status):
        if self.logged:
            return
        self.logged = True
        route = self.original_path or getattr(self, 'path', '')
        if route not in ('/aml/health', '/aml/add', '/aml/search', *self.V1_ALIASES,
                         '/aml/v2/health', '/aml/v2/add', '/aml/v2/search'):
            route = '<unknown>'
        record = dict(timestamp=datetime.now(timezone.utc).isoformat(), route=route,
                      op=route.rsplit('/', 1)[-1], status=status,
                      ms=round((time.monotonic() - self.started) * 1000, 3),
                      user_digest=self.user_hash, **self.metrics)
        try:
            with self.server.receipt_lock, open(self.server.receipts, 'ab') as receipt:
                receipt.write(encoded(record) + b'\n')
        except Exception as error:
            with self.server.receipt_lock:
                kind = (type(error).__name__, getattr(error, 'errno', None))
                if kind not in self.server.receipt_failures:
                    self.server.receipt_failures.add(kind)
                    with contextlib.suppress(Exception):
                        print('AML receipt unavailable: ' + kind[0], file=sys.stderr, flush=True)
        ms = round((time.monotonic() - self.started) * 1000, 3)
        path = getattr(self, 'path', '')
        path = path if path in ('/aml/health', '/aml/add', '/aml/search') else '<unknown>'
        method = getattr(self, 'command', '')
        method = method if method in ('GET', 'POST', 'HEAD', 'PUT', 'DELETE', 'OPTIONS', 'PATCH') else '<unknown>'
        with contextlib.suppress(Exception):
            print(json.dumps(dict(method=method, path=path, user_hash=self.user_hash,
                                  status=status, ms=ms, request_id_hash=self.request_hash,
                                  slow=ms >= self.server.slow_seconds * 1000)), flush=True)

    def capture(self, body, response):
        if not self.server.capture_dir:
            return
        try:
            operation = self.path.rsplit('/', 1)[-1]
            record = dict(ts=datetime.now(timezone.utc).isoformat(), op=operation,
                          route=self.original_path, user_digest=self.user_hash)
            if operation == 'search':
                record.update(query=body['query'], top_k_requested=self.metrics['top_k'],
                              returned=response['data'])
            else:
                record['items'] = [dict(chars=len(row['content']), sha256=digest(row['content']))
                                   for row in body['messages']]
            folder = Path(self.server.capture_dir)
            with self.server.receipt_lock:
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                # Only a private directory of ours: not a link, no group or other access.
                info = os.lstat(folder)
                if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise PermissionError('capture directory is not private')
                # Never follow a link or wait on a FIFO; append only to a regular file.
                with open(folder / 'capture.jsonl', 'ab',
                          opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK,
                                                             0o600)) as capture:
                    if not stat.S_ISREG(os.fstat(capture.fileno()).st_mode):
                        raise PermissionError('capture target is not a regular file')
                    os.fchmod(capture.fileno(), 0o600)
                    capture.write(encoded(record) + b'\n')
        except Exception as error:
            with contextlib.suppress(Exception):
                print('AML capture unavailable: ' + type(error).__name__, file=sys.stderr, flush=True)

    def respond(self, status, body):
        data = encoded(body)
        rows = body.get('data', []) if isinstance(body, dict) else []
        self.metrics.update(response_bytes=len(data), hits=len(rows),
                            rows_with_newline=sum('\n' in row['content'] for row in rows))
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Connection', 'close')
            if status == 429:
                self.send_header('Retry-After', '60')
            self.end_headers()
            if self.command != 'HEAD' or self.path != '/aml/v2/health':
                self.wfile.write(data)
            else:
                self.metrics['response_bytes'] = 0
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass
        finally:
            self.receipt(status)

    def send_error(self, code, message=None, explain=None):
        self.respond(code, {'detail': {'reason': 'invalid HTTP request'}})

    # AML's v0.27.0 binding uses /aml/v1/<op>; accept it as an alias of /aml/<op>.
    V1_ALIASES = {'/aml/v1/health': '/aml/health', '/aml/v1/add': '/aml/add', '/aml/v1/search': '/aml/search'}

    # AML binds one endpoint per key, so a new version reuses /aml/v1/<op>. With
    # AML_V1_ROUTES=v2 those bound paths are served by v2 (never by the frozen path).
    V1_TO_V2 = {'/aml/v1/health': '/aml/v2/health', '/aml/v1/add': '/aml/v2/add', '/aml/v1/search': '/aml/v2/search'}

    def route_v1_to_v2(self):
        if getattr(self.server, 'v1_to_v2', False):
            self.path = self.V1_TO_V2.get(self.path, self.path)

    def do_HEAD(self):
        self.original_path = self.path
        self.route_v1_to_v2()
        if self.path == '/aml/v2/health' and (self.server.v2 or self.server.v2_failed):
            self.do_GET()
        else:
            self.send_error(501)

    def do_GET(self):
        if self.command != 'HEAD':  # do_HEAD already kept the incoming path
            self.original_path = self.path
        self.route_v1_to_v2()
        if self.server.v2_failed and self.path.startswith('/aml/v2/'):
            self.respond(503, {'detail': {'reason': 'v2 unavailable'}})
            return
        if self.path == '/aml/v2/health' and self.server.v2:
            self.respond(200, {'status': 'ok'})
            return
        self.path = self.V1_ALIASES.get(self.path, self.path)
        if self.path == '/aml/health':
            self.respond(200, {'status': 'ok'})
        else:
            self.respond(404, {'detail': {'reason': 'unknown endpoint'}})

    def do_POST(self):
        self.original_path = self.path
        self.route_v1_to_v2()
        if self.server.v2_failed and self.path.startswith('/aml/v2/'):
            self.respond(503, {'detail': {'reason': 'v2 unavailable'}})
            return
        v2 = self.path in ('/aml/v2/add', '/aml/v2/search') and self.server.v2 is not None
        service = self.server.v2 if v2 else self.server.service
        self.path = self.V1_ALIASES.get(self.path, self.path)
        slot = None
        try:
            if not v2 and self.path not in ('/aml/add', '/aml/search'):
                raise APIError(404, 'unknown endpoint')
            if not authenticated(self.headers, service.token):
                raise APIError(401, 'authentication required')
            lengths = self.headers.get_all('Content-Length', [])
            if (self.headers.get('Transfer-Encoding') or len(lengths) != 1
                    or not re.fullmatch(r'[0-9]{1,10}', lengths[0])):
                raise APIError(400, 'one Content-Length required; transfer encoding unsupported')
            length = int(lengths[0])
            if length > MAX_BYTES:
                raise APIError(413, 'request exceeds 30 MiB')
            if not service.slots.acquire(blocking=False):
                raise APIError(429, 'worker capacity exhausted; retry later')
            slot = service.slots
            self.connection.settimeout(max(0.001, self.deadline - time.monotonic()))
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise APIError(408, 'incomplete request body or deadline exceeded')
            try:
                body = json.loads(raw, parse_constant=lambda _value: (_ for _ in ()).throw(ValueError()))
            except (ValueError, UnicodeError, RecursionError):
                raise APIError(400, 'invalid JSON') from None
            if isinstance(body, dict):
                value = body.get('top_k', 100) if self.path.endswith('/search') else None
                self.metrics['top_k'] = value if type(value) is int else None
                self.user_hash = digest(body['user_id']) if isinstance(body.get('user_id'), str) else None
                self.request_hash = digest(body['request_id']) if isinstance(body.get('request_id'), str) else None
            reserved_slot, slot = slot, None
            response = service.execute(self.path.rsplit('/', 1)[1], body,
                                                   self.deadline, reserved_slot)
            self.respond(200, response)
            self.capture(body, response)  # after the reply, so capture can never delay it
        except APIError as error:
            if self.server.item_fields == 'v2' and error.degraded_reasons:
                self.metrics.update(degraded=True, degraded_reasons=error.degraded_reasons)
            self.respond(error.status, {'detail': {'reason': error.reason}})
        except (TimeoutError, OSError):
            self.respond(408, {'detail': {'reason': 'request interrupted or deadline exceeded'}})
        except Exception:
            self.respond(500, {'detail': {'reason': 'internal service error'}})
        finally:
            if slot is not None:
                slot.release()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, service, port=8791, slow_seconds=10, v2=None, v2_failed=False):
        self.service, self.slow_seconds, self.v2 = service, slow_seconds, v2
        if v2 is not None:
            v2.slots = service.slots  # AML_WORKERS bounds both route families together
        self.v2_failed, self.receipt_failures = v2_failed, set()
        self.receipts = Path(os.environ.get('AML_RECEIPTS', str(service.root / 'receipts.jsonl')))
        self.receipt_lock = threading.Lock()
        self.capture_dir = os.environ.get('AML_CAPTURE_DIR')
        self.item_fields = os.environ.get('AML_ITEM_FIELDS') or 'v1'
        super().__init__(('127.0.0.1', port), Handler)

    def handle_error(self, request, client_address):
        # Never print request exception tracebacks or raw addresses/bodies.
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    search_mode = os.environ.get('AML_SEARCH_MODE') or 'textual'
    if search_mode not in ('textual', 'coding'):
        parser.exit(1, 'AML_SEARCH_MODE must be textual or coding\n')
    v1_routes = os.environ.get('AML_V1_ROUTES') or 'frozen'
    if v1_routes not in ('frozen', 'v2') or (v1_routes == 'v2' and not os.environ.get('AML_V2_DB_ROOT')):
        parser.exit(1, 'AML_V1_ROUTES must be frozen, or v2 with AML_V2_DB_ROOT set\n')
    if (os.environ.get('AML_ITEM_FIELDS') or 'v1') not in ('v1', 'v2'):
        parser.exit(1, 'AML_ITEM_FIELDS must be v1 or v2\n')
    if adapter_version() not in ('1', '2'):
        parser.exit(1, 'AML_ADAPTER_VERSION must be 1 or 2\n')
    local_network_only()
    os.umask(0o077)
    token = os.environ.get('AML_ADDSEARCH_TOKEN', '')
    root = Path(os.environ['AML_DB_ROOT']).expanduser().resolve()
    service = Service(root, token, int(os.environ.get('AML_WORKERS', '4')),
                      float(os.environ.get('AML_REQUEST_TIMEOUT_SECONDS', '1800')),
                      runner=partial(run_worker, search_mode=search_mode))
    # One server per database root; worker file locks also survive parent exit.
    with contextlib.ExitStack() as stack:
        lease = stack.enter_context(open(root / '.server.lock', 'a'))
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prune_generations(root)
        prepare_model_cache(root)
        v2, v2_failed = None, False
        if os.environ.get('AML_V2_DB_ROOT'):
            try:
                with contextlib.ExitStack() as v2stack:
                    v2root = Path(os.environ['AML_V2_DB_ROOT']).expanduser().resolve()
                    if v2root == root or v2root in root.parents or root in v2root.parents:
                        raise ValueError('v1 and v2 roots must be disjoint')
                    v2root.mkdir(parents=True, exist_ok=True)
                    v2root.chmod(0o700)
                    lease2 = v2stack.enter_context(open(v2root / '.server.lock', 'a'))
                    fcntl.flock(lease2, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    prune_generations(v2root)
                    prepare_model_cache(v2root)
                    v2 = Service(v2root, token, int(os.environ.get('AML_WORKERS', '4')), service.timeout,
                                 partial(run_worker, search_mode='v2'))
                    stack.enter_context(v2stack.pop_all())
            except Exception:
                v2_failed = True
                with contextlib.suppress(Exception):
                    print('AML v2 unavailable: preparation failed', file=sys.stderr, flush=True)
            finally:
                os.environ.update(LCM_LONGMEMEVAL_FASTEMBED_CACHE=str(root / '.model-cache'),
                                  FASTEMBED_CACHE_PATH=str(root / '.model-cache'))
        with Server(service, int(os.environ.get('AML_PORT', '8791')),
                    float(os.environ.get('AML_SLOW_SECONDS', '10')), v2=v2, v2_failed=v2_failed) as server:
            server.v1_to_v2 = v1_routes == 'v2'
            start = dict(event='start', search_mode=search_mode)
            if server.v1_to_v2:
                start['v1_routes'] = 'v2'
            if server.item_fields == 'v2':
                start['item_fields'] = 'v2'
            if adapter_version() != '1':
                start['adapter_version'] = int(adapter_version())
            print(json.dumps(start), flush=True)
            server.serve_forever()


if __name__ == '__main__':
    main()
