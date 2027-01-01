"""Describe and expand handlers behind the public tools facade."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Dict

from . import tools as _tools
from .head_copy import evidence_start, words_start
from .ingest_content import _BASE64_RUN_RE, _DATA_URI_BASE64_RE, _replace_wrapped_base64_blocks, looks_like_long_base64

logger = logging.getLogger(__name__)

_UNCUT = re.compile(r"\[(?:inline data, \d+ characters|Externalized LCM ingest payload:[^\[\]]{1,500})\]")
_BRANCH_LOOK_FAILED = "could not check whether this chat is a branch of another one, try again"
_BRANCH_LOOK_S = 1.0  # one look into Hermes' database and ours, waiting for a lock and reading


def _branch_origins(engine: Any) -> list[tuple[list[str], int | None]] | None:
    """The chats that the current one was made from with Hermes' ``/branch``, nearest first (#3809).

    Each is ``(its session ids, the last stored message that the branch has from it)``; None in the second place if that
    point can't be told. Nothing is recorded for this: Hermes keeps the marker and the time of every copied message.
    An empty list for any other chat, and where Hermes' database isn't there or never had this; None if a look at it failed."""
    current, state_db_path = engine.current_session_id, getattr(engine, "_state_db_path", None)
    if not isinstance(current, str) or not current or _tools._reader_any_session(engine):
        return []
    try:
        path, store_path = state_db_path(), Path(engine._store.db_path)
    except Exception:  # an engine without Hermes, or a folder that LCM-X may not read
        return []
    try:
        if not path.exists() or not store_path.exists():
            return []
        origins: list[tuple[list[str], int | None]] = []
        copied: list[tuple[float, str, str]] | None = None
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=_BRANCH_LOOK_S)) as host:
            deadline = time.monotonic() + _BRANCH_LOOK_S
            host.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            host.execute("ATTACH DATABASE ? AS lcm", (store_path.resolve().as_uri() + "?mode=ro",))
            ids, seen = [current, *engine._rotation_predecessor_session_ids(current)], {current}
            while (step := _branch_step(host, ids)) is not None and step[1] not in seen:
                child, parent, platform = step
                seen.add(parent)
                ids = [parent, *engine._rotation_predecessor_session_ids(parent)]
                rows = _copied_rows(host, child, ids)
                if copied is not None and (not copied or copied[-1] in rows):  # the branch was made within these rows
                    rows = rows[:rows.index(copied[-1]) + 1] if copied else []
                copied = rows
                if not any(engine._session_id_matches_lcm_bypass_filters(sid, platform=platform) for sid in ids):
                    origins.append((ids, _last_stored(host, ids, copied)))
        return origins
    except Exception as exc:
        if isinstance(exc, sqlite3.OperationalError) and str(exc).startswith("no such"):
            return []  # a database without these tables or columns: asking again changes nothing
        logger.debug("LCM could not read which chat session %s was branched from", current, exc_info=True)
        return None


def _branch_step(host: sqlite3.Connection, ids: list[str]) -> tuple[str, str, str] | None:
    """The branch among ``ids`` (one chat, newest session first), the session it was copied from and that one's platform."""
    for sid in ids:
        row = host.execute("SELECT parent_session_id, model_config FROM sessions WHERE id = ?", (sid,)).fetchone()
        try:
            config = json.loads(row[1] or "{}") if row else {}
        except ValueError:
            continue
        parent = config.get("_branched_from") if isinstance(config, dict) else None
        # A session that goes on after a compaction can carry the marker of the one before it.
        if parent and isinstance(parent, str) and row[0] in (None, "", parent):
            source = host.execute("SELECT source FROM sessions WHERE id = ?", (parent,)).fetchone()
            return sid, parent, str(source[0] or "") if source else ""
    return None


def _copied_rows(host: sqlite3.Connection, child: str, parents: list[str]) -> list[tuple[float, str, str]]:
    """Time, role and tool call of the unbroken run of the first chat's messages at the start of the branch."""
    own = host.execute(
        "SELECT c.id FROM main.messages c WHERE c.session_id = ? AND NOT EXISTS (SELECT 1 FROM main.messages p "
        "WHERE p.session_id IN (SELECT value FROM json_each(?)) AND p.timestamp = c.timestamp AND p.role = c.role "
        "AND coalesce(p.tool_call_id, '') = coalesce(c.tool_call_id, '')) ORDER BY c.id LIMIT 1",
        (child, json.dumps(parents))).fetchone()
    return host.execute("SELECT timestamp, role, coalesce(tool_call_id, '') FROM main.messages WHERE session_id = ? AND id < ? "
                        "ORDER BY id", (child, own[0] if own else 1 << 62)).fetchall()


def _last_stored(host: sqlite3.Connection, ids: list[str], copied: list[tuple[float, str, str]]) -> int | None:
    """The newest of these messages that LCM-X holds. If it was stored late, behind messages that the branch doesn't have:
    an older one stored before those, so that the point is too early rather than too late."""
    stored = host.execute("SELECT store_id, observed_at, role, coalesce(tool_call_id, '') FROM lcm.messages "
                          "WHERE session_id IN (SELECT value FROM json_each(?)) ORDER BY store_id", (json.dumps(ids),)).fetchall()
    place = {row: n for n, row in enumerate(copied)}
    held = [(place[row[1:]], row[0]) for row in stored if row[1:] in place]
    if not held:
        return None
    last = max(held)[0]

    order: dict[tuple[float, str, str], int] = {}  # where Hermes has each message of the first chat
    for row in host.execute("SELECT timestamp, role, coalesce(tool_call_id, '') FROM main.messages "
                            "WHERE session_id IN (SELECT value FROM json_each(?)) ORDER BY id", (json.dumps(ids),)):
        order.setdefault(row, len(order))

    def behind(row: tuple[float | None, str, str]) -> bool:  # not copied, and said at or after the end of the copied ones
        if row[0] is None or row in place:
            return False
        return order[row] > order[copied[-1]] if row in order and copied[-1] in order else row[0] >= copied[-1][0]

    later = next((row[0] for row in stored if behind(row[1:])), None)
    point = min(store_id for n, store_id in held if n == last)
    if later is not None and point > later:
        point = max((store_id for _, store_id in held if store_id < later), default=0)
    first = host.execute(  # the same message, stored before without its time: what lies between can be later
        "SELECT MIN(m.store_id) FROM lcm.messages m, lcm.messages p WHERE p.store_id = ? AND m.role = p.role AND m.content = p.content "
        "AND coalesce(m.tool_call_id, '') = coalesce(p.tool_call_id, '') AND m.observed_at IS NULL AND m.store_id < p.store_id AND m.session_id IN (SELECT value FROM json_each(?))",
        (point, json.dumps(ids))).fetchone()[0]
    point = first or point
    bare = host.execute("SELECT store_id, role, coalesce(tool_call_id, ''), coalesce(content, '') FROM lcm.messages WHERE session_id IN "
                        "(SELECT value FROM json_each(?)) AND observed_at IS NULL AND store_id < ? ORDER BY store_id",
                        (json.dumps(ids), point)).fetchall()
    if bare:  # one of them is later if Hermes has the same message only behind the copied ones
        said: tuple[set[Any], set[Any]] = (set(), set())
        for when, role, call, text in host.execute(
                "SELECT timestamp, role, coalesce(tool_call_id, ''), coalesce(content, '') FROM main.messages "
                "WHERE session_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),)):
            said[behind((when, role, call))].update({(role, "call", call or text), (role, "text", text)})
        later_only = said[True] - said[False]
        stop = next((store_id for store_id, role, call, text in bare
                     if {(role, "call", call or text), (role, "text", text)} & later_only), point + 1)
        point = max((store_id for store_id in (point, *(row[1] for row in held)) if store_id < stop), default=0)
    return point or None


def _origin_rows(origins: list[tuple[list[str], int | None]]) -> str:
    return json.dumps([[sid, last] for ids, last in origins if last is not None for sid in ids])


def _branch_point(engine: Any, session_id: str) -> dict[str, Any]:
    """For an answer from a named chat: the last message the current chat has from it, if it was branched from it."""
    current = engine.current_session_id
    if not session_id or session_id == current or session_id in _tools._session_and_lineage(engine, current):
        return {}  # found in its own chat: no look
    origins = _branch_origins(engine)
    if origins is None:
        return {"branch_point_error": _BRANCH_LOOK_FAILED}
    return next(({"branch_point_store_id": last} for ids, last in origins if session_id in ids), {})


def _branch_note(origins: list[tuple[list[str], int | None]] | None) -> str:
    """What a "not found in current session" adds in a branch; nothing in any other chat."""
    if origins is None:
        return f"; {_BRANCH_LOOK_FAILED}"
    if not origins:
        return ""
    ids, last = origins[0]
    point = f" up to store_id {last}" if last is not None else ""
    return f"; this chat was branched from session {ids[0]}: read its messages{point} with lcm_load_session(session_id={ids[0]!r})"


def _branch_origin_node(engine: Any, node_id: Any, origins: list[tuple[list[str], int | None]]) -> int | None:
    """The branching point, if this summary's messages are all of these chats and lie at or before it, else None."""
    row = engine._dag.connection.execute(
        """WITH RECURSIVE walk(source_type, source_id) AS (
               SELECT n.source_type, CAST(j.value AS INTEGER) FROM summary_nodes n, json_each(n.source_ids) j WHERE n.node_id = ?
               UNION SELECT child.source_type, CAST(j.value AS INTEGER) FROM summary_nodes child
               JOIN walk ON walk.source_type = 'nodes' AND child.node_id = walk.source_id JOIN json_each(child.source_ids) j
           ) SELECT COUNT(DISTINCT walk.source_id), COUNT(DISTINCT m.store_id), MAX(json_extract(o.value, '$[1]')) FROM walk
           LEFT JOIN (messages m JOIN json_each(?) o ON m.session_id = json_extract(o.value, '$[0]')
                      AND m.store_id <= json_extract(o.value, '$[1]')) ON m.store_id = walk.source_id
           WHERE walk.source_type = 'messages'""", (node_id, _origin_rows(origins))).fetchone()
    return row[2] if row[0] == row[1] else None


def _branch_origin_payload(engine: Any, ref: str, origins: list[tuple[list[str], int | None]]) -> dict[str, Any] | None:
    """A stored payload that a message of these chats at or before the branching point belongs to, else None."""
    payload = _tools._get_externalized_payload(
        engine, ref, allowed_session_ids={sid for ids, last in origins if last is not None for sid in ids} or {""},
        require_profile_containment=True)
    if payload is None:
        return None
    named = engine._store.connection.execute(
        "SELECT 1 FROM json_each(?) o JOIN messages m ON m.session_id = json_extract(o.value, '$[0]') "
        "AND m.store_id <= json_extract(o.value, '$[1]') WHERE instr(m.content, ?) OR instr(m.tool_calls, ?) "
        "OR (m.tool_call_id = ? AND m.content = ?) LIMIT 1",
        (_origin_rows(origins), ref, ref, payload.get("tool_call_id") or None, str(payload.get("content") or ""))).fetchone()
    return payload if named else None


def _without_inline_data(text: str) -> str:
    """``text`` with a mark in place of each payload that the ingest protection would have moved into a file (#158)."""
    def mark(payload: str) -> str:
        data = payload.rstrip("\r\n")  # a wrapped block comes with its last line break
        return f"[inline data, {len(data)} characters]{payload[len(data):]}"

    text = _DATA_URI_BASE64_RE.sub(lambda m: mark(m[0]), text)
    if r"\/" in text:  # JSON may escape each slash. Keep the spelling of paths and ordinary arguments.
        def unescaped(match):
            data = match[0].replace(r"\/", "/")
            return mark(data) if looks_like_long_base64(data) else match[0]

        text = re.sub(r"(?<![A-Za-z0-9+/=_-])(?:[A-Za-z0-9+/=_-]|\\/){4096,}", unescaped, text)
    text = _BASE64_RUN_RE.sub(lambda m: mark(m[0]) if looks_like_long_base64(m[0]) else m[0], text)
    return _replace_wrapped_base64_blocks(text, mark)


def _shown_tool_calls(stored: dict[str, Any], max_tokens: int | None = None, content: str = "") -> tuple[dict[str, Any], int]:
    """The message's tool calls as fields for its answer, and the tokens of ``content``, names and arguments (#2519).

    With ``max_tokens``, the calls share what ``content`` leaves of it, in their order, but each gets at least 200
    characters of its arguments; without it, each gets 400. No fields for a message without calls. A form that is not
    the usual one is shown as text, inline data as a mark. No cut splits a mark or a placeholder. The hint stands
    beside the list: the cloud reader rewrites ids only there. Names are capped at the same 200 or 400 characters."""
    calls = stored.get("tool_calls")
    if not calls:
        return {}, 0
    from .tokens import count_tokens

    def text(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)

    def cut(arguments: str, size: int) -> str:
        marks = _UNCUT.finditer(arguments)
        return arguments[:next((m.end() for m in marks if m.start() < size < m.end()), size)]

    least = 400 if max_tokens is None else 200
    wanted: list[tuple[str, bool, str, int]] = []
    for call in calls if isinstance(calls, list) else [calls]:
        fields = call if isinstance(call, dict) else {}
        fields = fields["function"] if isinstance(fields.get("function"), dict) else fields
        name = fields.get("name")
        name = "" if name is None else _without_inline_data(text(name))
        shown_name = cut(name, least)
        arguments = text(fields.get("arguments", call))
        wanted.append((shown_name, len(shown_name) < len(name), _without_inline_data(arguments), len(arguments)))
    used = count_tokens(content) + sum(count_tokens(name) + count_tokens(cut(arguments, least)) for name, _, arguments, _ in wanted)
    shown: list[dict[str, Any]] = []
    for name, name_truncated, arguments, stored_chars in wanted:
        part = cut(arguments, least)
        if max_tokens is not None and used < max_tokens and len(part) < len(arguments):
            before = count_tokens(part)
            fits, _ = _tools._truncate_text_to_token_budget(arguments, before + max_tokens - used)
            part = max(part, cut(arguments, len(fits)), key=len)
            used += count_tokens(part) - before
        shown.append({"name": name, "arguments": part, "arguments_chars": stored_chars,
                      **({"name_truncated": True} if name_truncated else {}),
                      **({"arguments_truncated": True} if len(part) < len(arguments) else {})})
    result: dict[str, Any] = {"tool_calls": shown}
    if stored.get("session_id") and any("name_truncated" in call or "arguments_truncated" in call for call in shown):
        result["session_hint"] = (f"lcm_load_session(session_id={stored['session_id']!r}, "
                                  f"after_store_id={stored['store_id'] - 1}, limit=1)")
    return result, used


def lcm_describe(args: Dict[str, Any], **kwargs: Any) -> str:
    """Inspect a summary node's subtree or get session DAG overview."""
    engine = _tools._require_engine(kwargs)
    if engine is None:
        return _tools.json.dumps({"error": "LCM engine not initialized"})  # type: ignore[attr-defined, no-any-return]

    externalized_ref = str(args.get("externalized_ref") or "").strip()
    if externalized_ref:
        # Externalized payloads are current-session objects; an explicit
        # session_id alongside the ref would be silently ignored below and the
        # response could misattribute current-session content to the requested
        # archive session. Reject the combination before dereferencing, the
        # same way lcm_expand validates its mode arguments.
        if "session_id" in args:
            return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
                {
                    "error": "externalized_ref cannot be combined with "
                    "session_id; externalized payloads are current-session "
                    "objects"
                }
            )
        payload = _tools._get_externalized_payload(engine, externalized_ref)
        if payload is None:
            return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
                {
                    "error": f"Externalized payload {externalized_ref} not found in current session"
                }
            )
        return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
            {
                "externalized_ref": externalized_ref,
                "kind": payload.get("kind", "tool_result"),
                "tool_call_id": payload.get("tool_call_id", ""),
                "role": payload.get("role", ""),
                "session_id": payload.get("session_id", ""),
                "field_path": payload.get("field_path", ""),
                "content_chars": payload.get("content_chars", 0),
                "content_bytes": payload.get("content_bytes", 0),
                "created_at": payload.get("created_at"),
                "content_preview": (payload.get("content") or "")[:500],
            }
        )

    node_id = args.get("node_id")
    session_id_explicit = "session_id" in args
    session_id_arg = args.get("session_id")
    if session_id_explicit:
        if not isinstance(session_id_arg, str) or not session_id_arg.strip():
            return _tools.json.dumps({"error": "session_id must be a non-empty string"})  # type: ignore[attr-defined, no-any-return]
        session_id = session_id_arg.strip()
    else:
        session_id = engine.current_session_id

    if node_id is not None:
        node = _tools._get_session_node(engine, node_id, session_id=session_id)
        if node is None:
            scope = (
                f"session {session_id}" if session_id_explicit else "current session"
            )
            return _tools.json.dumps({"error": f"Node {node_id} not found in {scope}"})  # type: ignore[attr-defined, no-any-return]
        info = engine._dag.describe_subtree(node_id)
        provenance = engine._dag.get_node_provenance(node.node_id)  # #441
        if provenance is not None:
            info.update(provenance)
        if session_id_explicit:
            info["session_id"] = node.session_id
            info["expand_hint"] = _tools._session_expand_hint(node.node_id, node.session_id)
            for child in info.get("children", []):
                child["expand_hint"] = _tools._session_expand_hint(
                    child["node_id"], node.session_id
                )
        return _tools.json.dumps(info)  # type: ignore[attr-defined, no-any-return]

    depth_stats = engine._dag.get_session_depth_stats(session_id)
    depth_samples = engine._dag.get_session_depth_samples(
        session_id,
        per_depth_limit=20,
        depths=list(depth_stats),
    )
    overview: Dict[str, Any] = {
        "session_id": session_id,
        "store_message_count": engine._store.get_session_count(session_id),
        "depths": {},
    }

    for depth, stats in sorted(depth_stats.items()):
        nodes = depth_samples.get(depth, [])
        overview["depths"][f"d{depth}"] = {
            "count": stats["count"],
            "total_tokens": stats["tokens"],
            "total_source_tokens": stats["source_tokens"],
            "nodes": [
                {
                    "node_id": node.node_id,
                    "token_count": node.token_count,
                    "expand_hint": (
                        _tools._session_expand_hint(node.node_id, node.session_id)
                        if session_id_explicit
                        else node.expand_hint
                    ),
                }
                for node in nodes
            ],
        }

    return _tools.json.dumps(overview)  # type: ignore[attr-defined, no-any-return]


def lcm_expand(args: Dict[str, Any], **kwargs: Any) -> str:
    """Expand a summary node, externalized payload, or raw message to its content.

    Mode selection (exactly one is required):
    - ``externalized_ref``: open a stored payload; current session by default, pass ``session_id`` for another
    - ``store_id``: fetch a single raw message by store_id; works across sessions
    - ``node_id``: expand a summary node to its source content (explicit ``session_id`` required cross-session)

    ``session_id`` is valid with ``node_id`` or ``externalized_ref`` only.
    Omitting it preserves current-session lookup. Carried-over
    current-session nodes may reference raw source rows from the previous session.
    """
    engine = _tools._require_engine(kwargs)
    if engine is None:
        return _tools.json.dumps({"error": "LCM engine not initialized"})  # type: ignore[attr-defined, no-any-return]

    externalized_ref = str(args.get("externalized_ref") or "").strip()
    raw_store_id_arg = args.get("store_id")
    raw_node_id_arg = args.get("node_id")

    modes_provided: list[str] = []
    if externalized_ref:
        modes_provided.append("externalized_ref")
    if raw_store_id_arg is not None:
        modes_provided.append("store_id")
    if raw_node_id_arg is not None:
        modes_provided.append("node_id")

    if len(modes_provided) > 1:
        return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
            {
                "error": (
                    "Provide only one of node_id, externalized_ref, store_id "
                    f"(got {', '.join(modes_provided)})"
                ),
            }
        )
    if not modes_provided:
        return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
            {
                "error": "node_id, externalized_ref, or store_id is required",
            }
        )

    session_id_explicit = "session_id" in args
    session_id_arg = args.get("session_id")
    if session_id_explicit and not ({"node_id", "externalized_ref"} & set(modes_provided)):
        return _tools.json.dumps({"error": "session_id is only valid with node_id or externalized_ref"})  # type: ignore[attr-defined, no-any-return]
    if session_id_explicit:
        if not isinstance(session_id_arg, str) or not session_id_arg.strip():
            return _tools.json.dumps({"error": "session_id must be a non-empty string"})  # type: ignore[attr-defined, no-any-return]
        session_id = session_id_arg.strip()
    else:
        session_id = engine.current_session_id

    max_tokens = _tools._parse_positive_int(args.get("max_tokens", 4000), 4000)
    source_offset = _tools._parse_non_negative_int(args.get("source_offset", 0), 0)
    source_limit_arg = args.get("source_limit")
    source_limit = (
        _tools._parse_positive_int(source_limit_arg, 0)
        if source_limit_arg is not None
        else None
    )
    content_offset = _tools._parse_non_negative_int(args.get("content_offset", 0), 0)
    raw_include_exact_ref = args.get("include_exact_ref", False)
    if not isinstance(raw_include_exact_ref, bool):
        return _tools.json.dumps({"error": "include_exact_ref must be a boolean"})  # type: ignore[attr-defined, no-any-return]
    include_exact_ref = raw_include_exact_ref
    if include_exact_ref and raw_store_id_arg is None:
        return _tools.json.dumps({"error": "include_exact_ref is supported only with store_id mode"})  # type: ignore[attr-defined, no-any-return]

    if externalized_ref:
        if session_id_explicit:
            payload = _tools._get_externalized_payload(
                engine, externalized_ref, report_damage=True,
                allowed_session_ids=_tools._session_and_lineage(engine, session_id),
                require_profile_containment=True,
            )
            if payload is None:
                return _tools.json.dumps({"error": f"Externalized payload {externalized_ref} not found in session {session_id}"})  # type: ignore[attr-defined, no-any-return]
        else:
            payload = _tools._get_externalized_payload(engine, externalized_ref, report_damage=True)
        if payload and "error" in payload:
            return json.dumps(payload)
        if payload is None:
            origins = _branch_origins(engine)
            payload = _branch_origin_payload(engine, externalized_ref, origins) if origins else None
        if payload is None:
            return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
                {
                    "error": f"Externalized payload {externalized_ref} not found in current session{_branch_note(origins)}"
                }
            )
        content = payload.get("content", "")
        sliced = _tools._slice_content_for_response(content, max_tokens, content_offset)
        return _tools.json.dumps(  # type: ignore[attr-defined, no-any-return]
            {
                "externalized_ref": externalized_ref,
                "source_type": "externalized_payload",
                "kind": payload.get("kind", "tool_result"),
                "tool_call_id": payload.get("tool_call_id", ""),
                "role": payload.get("role", ""),
                "session_id": payload.get("session_id", ""),
                "field_path": payload.get("field_path", ""),
                "content_chars": payload.get("content_chars", len(content)),
                "content_bytes": payload.get("content_bytes", 0),
                "content": sliced["content"],
                "content_offset": sliced["content_offset"],
                "content_returned_chars": sliced["content_returned_chars"],
                "content_truncated": sliced["content_truncated"],
                "next_content_offset": sliced["next_content_offset"],
                "has_more": sliced["has_more"],
                **_branch_point(engine, payload.get("session_id") or ""),
            }
        )

    if raw_store_id_arg is not None:
        try:
            store_id = int(raw_store_id_arg)
        except (TypeError, ValueError, OverflowError):
            return _tools.json.dumps({"error": "store_id must be an integer"})  # type: ignore[attr-defined, no-any-return]
        stored = engine._store.get(store_id)
        if stored is None:
            return _tools.json.dumps({"error": f"Message store_id {store_id} not found"})  # type: ignore[attr-defined, no-any-return]
        transcript_content = stored.get("content", "") or ""
        start = words_start(getattr(engine._store, "connection", None), stored) or 0
        # A search quotes the stored row, and what it quotes can stand in the summary: only a call without a place goes
        # straight to the person's words.
        taken_off = content_offset < start and args.get("content_offset") is None
        sliced = _tools._slice_content_for_response(
            transcript_content, max_tokens, start if taken_off else content_offset
        )
        if taken_off:
            sliced["content"] = _tools._SUMMARY_TAKEN_OFF + sliced["content"]
        engine_session_id = engine.current_session_id
        stored_session_id = stored.get("session_id", "")
        result: Dict[str, Any] = {
            "store_id": store_id,
            "source_type": "raw_message",
            "session_id": stored_session_id,
            "source": stored.get("source") or "",
            "conversation_id": stored.get("conversation_id") or "",
            "role": stored.get("role"),
            "timestamp": stored.get("timestamp", 0),
            "tool_call_id": stored.get("tool_call_id") or "",
            "from_current_session": bool(engine_session_id)
            and stored_session_id == engine_session_id,
            "content": sliced["content"],
            "content_chars": sliced["content_chars"],
            "content_offset": sliced["content_offset"],
            "content_returned_chars": sliced["content_returned_chars"],
            "content_truncated": sliced["content_truncated"],
            "next_content_offset": sliced["next_content_offset"],
            "has_more": sliced["has_more"],
        }
        result.update(_shown_tool_calls(stored, max_tokens, sliced["content"])[0])
        if content_offset < start:
            result["summary_in_front"] = (
                f"Everything before content_offset={start} in this row is LCM-X's own summary, not the person's words."
                + (" content_offset=0 shows it." if taken_off else "")
            )
        exact_start = max(sliced["content_offset"], start)  # A reference stands for the row's role, so for its own words only.
        exact_end = sliced["content_offset"] + sliced["content_returned_chars"]
        if include_exact_ref:
            # The displayed task or file preview can include text that cannot be cited.
            exact_start = max(exact_start, evidence_start(getattr(engine._store, "connection", None), stored))
        if include_exact_ref and exact_end > exact_start:
            result["exact_ref"] = f"lcm:{store_id}:{exact_start}-{exact_end}"
        # Surface externalized-payload metadata when the row references one. Content
        # is not hydrated by default, mirroring the existing _expand_message_sources
        # default. Externalized lookup remains session-scoped (per the existing
        # _get_externalized_payload contract); cross-session rows carry an
        # explicit-session expand hint when their session is recorded.
        ref_values = [transcript_content]
        if stored.get("tool_calls"):
            try:
                ref_values.append(
                    _tools.json.dumps(  # type: ignore[attr-defined]
                        stored.get("tool_calls"), ensure_ascii=False, sort_keys=True
                    )
                )
            except (TypeError, ValueError):
                ref_values.append(str(stored.get("tool_calls")))
        refs: list[str] = []
        for value in ref_values:
            if not isinstance(value, str):
                continue
            for found_ref in _tools.extract_ingest_externalized_refs(value):  # type: ignore[attr-defined]
                if found_ref not in refs:
                    refs.append(found_ref)
            legacy_ref = _tools.extract_externalized_ref(value)  # type: ignore[attr-defined]
            if legacy_ref and legacy_ref not in refs:
                refs.append(legacy_ref)
        if refs:
            result["externalized_refs"] = refs
            result["externalized_ref"] = refs[0]
            if (
                bool(engine_session_id) and stored_session_id == engine_session_id
            ) or _tools._reader_any_session(engine):
                payload_summaries = []
                for ref in refs:
                    payload = _tools._get_externalized_payload(engine, ref)
                    if payload is None:
                        continue
                    payload_summary = dict(payload)
                    payload_summary.pop("content", None)
                    payload_summaries.append(payload_summary)
                if payload_summaries:
                    result["externalized_payloads"] = payload_summaries
                    result["externalized"] = payload_summaries[0]
            else:
                if stored_session_id:
                    result["externalized_note"] = (
                        "Externalized payload metadata is session-scoped; "
                        "to read this payload from another session call lcm_expand with externalized_ref "
                        "and the row's session_id (see externalized_expand_hint)."
                    )
                    result["externalized_expand_hint"] = _tools._externalized_expand_hint(refs[0], stored_session_id)
                else:
                    result["externalized_note"] = (
                        "Externalized payload metadata is session-scoped; "
                        "cross-session ref is surfaced for traceability only and cannot be expanded in this version."
                    )
        result.update(_branch_point(engine, stored_session_id))
        return _tools.json.dumps(result)  # type: ignore[attr-defined, no-any-return]

    assert raw_node_id_arg is not None
    node_id = raw_node_id_arg
    answer_from: dict[str, Any] = {}  # which chat, for an answer from a named one or from the one this was branched from
    node = _tools._get_session_node(engine, node_id, session_id=session_id)
    if node is None and not session_id_explicit:
        origins = _branch_origins(engine)
        point = _branch_origin_node(engine, node_id, origins) if origins else None
        if point is None:
            return _tools.json.dumps({"error": f"Node {node_id} not found in current session{_branch_note(origins)}"})  # type: ignore[attr-defined, no-any-return]
        node = engine._dag.get_node(node_id)
        answer_from = {"session_id": node.session_id, "branch_point_store_id": point}
    elif node is not None and session_id_explicit:
        answer_from = {"session_id": node.session_id, **_branch_point(engine, node.session_id)}
    if node is None:
        return _tools.json.dumps({"error": f"Node {node_id} not found in session {session_id}"})  # type: ignore[attr-defined, no-any-return]

    if node.source_type == "messages":
        messages, pagination = _tools._expand_message_sources(
            engine,
            node,
            max_tokens=max_tokens,
            source_offset=source_offset,
            source_limit=source_limit,
            content_offset=content_offset,
            show_tool_calls=True,
        )
        result = {
            "node_id": node_id,
            "depth": node.depth,
            "source_type": "messages",
            "expanded": messages,
            "pagination": pagination,
        }
        result.update(answer_from)
        return _tools.json.dumps(result)  # type: ignore[attr-defined, no-any-return]

    if node.source_type == "nodes":
        children, pagination = _tools._expand_child_nodes(
            engine,
            node,
            max_tokens=max_tokens,
            source_offset=source_offset,
            source_limit=source_limit,
            session_id=node.session_id,
        )
        result = {
            "node_id": node_id,
            "depth": node.depth,
            "source_type": "nodes",
            "expanded": children,
            "pagination": pagination,
        }
        if answer_from:
            result.update(answer_from)
            for child in result["expanded"]:
                child["expand_hint"] = _tools._session_expand_hint(
                    child["node_id"], node.session_id
                )
        return _tools.json.dumps(result)  # type: ignore[attr-defined, no-any-return]

    return _tools.json.dumps({"error": f"Unknown source_type: {node.source_type}"})  # type: ignore[attr-defined, no-any-return]
