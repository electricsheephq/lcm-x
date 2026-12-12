"""Verify survival views with the scored plugin's pure codec and an original occurrence witness."""
from __future__ import annotations

import hashlib
import importlib
import sys
import types
from pathlib import Path


def codec(tree):
    path = Path(tree).resolve()
    name = "_reliability_codec_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    return importlib.import_module(name + ".survival_codec")


def _available_codec(tree):
    try:
        return codec(tree) if tree else None
    except (ImportError, OSError, SyntaxError):
        return None


def _candidates(text, role, renderer, by_id):
    for match in renderer.projection_mark_candidates(text, None):
        marked_role, tokens, sid, head, tail = match.groups()
        if marked_role != role or any(len(value) > 19 for value in (tokens, sid, head, tail)):
            continue  # SQLite store ids fit signed 64-bit; malformed markers remain ordinary expectations
        row = by_id.get(int(sid))
        if row is not None:
            yield row, (int(tokens), int(head), int(tail))


def _renders(text, row, sizes, renderer):
    source = dict(zip(("store_id", "session_id", "role", "content", "tool_calls", "tool_call_id"), row))
    return any(renderer.projected_fields(source, *sizes, legacy=legacy)["content"] == text
               for legacy in (False, True))


def tool_verifier(rows, group, tree):
    renderer = _available_codec(tree)
    if renderer is None:
        return None
    by_id = {r[0]: r for r in rows}

    def verify_tool(tag, session, seen, dispatch_sha):
        text = seen.get("projection")
        if not isinstance(text, str):
            return None
        call_id = seen["id"]
        for row, sizes in _candidates(text, "tool", renderer, by_id):
            if row[2] != "tool" or row[5] != call_id or group(row[1]) != session:
                continue
            digest = hashlib.sha256((row[3] or "").encode()).hexdigest()
            if digest != dispatch_sha:
                continue  # The head and tail cannot witness an altered middle.
            if _renders(text, row, sizes, renderer):
                return {"tag": tag, "session": session, "store_id": row[0], "role": "tool", "tool_call_id": call_id,
                        "projection_sha256": seen["sha"], "original_sha256": digest}
        return None

    return verify_tool


def verify(atts, rows, events, group, tree):
    """Only map an exactly regenerated view to an original witnessed in this or an earlier attempt.

    The full original hash is checked too: head/tail equality alone cannot detect an altered middle.
    An unavailable codec or unverified lookalike leaves the held bytes as an ordinary B2 expectation.
    """
    from .bars import attempt_group

    receipts = []
    renderer = _available_codec(tree)
    if renderer is None:
        return receipts
    ingress = {}
    attempt_index = -1
    for e in events:
        if e.get("event") in ("user_sent", "retry"):
            attempt_index += 1
        elif e.get("event") == "engine_ingress" and e.get("session"):
            ingress.setdefault(max(0, attempt_index), []).append(e)
    originals = {}
    by_id = {r[0]: r for r in rows}
    for i, a in enumerate(atts):
        g = attempt_group(a, group)
        originals.setdefault(g, set()).add(hashlib.sha256(a["persist"].encode()).hexdigest())
        for e in ingress.get(i, []):
            originals.setdefault(group(e["session"]), set()).update(
                r["sha256"] for r in e.get("occurrences", []) if r.get("role") == "user")
        held = a.get("held")
        if not isinstance(held, str):
            continue
        for row, sizes in _candidates(held, "user", renderer, by_id):
            if row[2] != "user" or group(row[1]) != g:
                continue
            digest = hashlib.sha256(row[3].encode()).hexdigest()
            if digest not in originals.get(g, set()):
                continue
            if _renders(held, row, sizes, renderer):
                a["held"] = row[3]
                receipts.append({"tag": a["tag"], "session": g, "store_id": row[0], "role": "user",
                                 "projection_sha256": hashlib.sha256(held.encode()).hexdigest(),
                                 "original_sha256": digest})
                break
    return receipts
