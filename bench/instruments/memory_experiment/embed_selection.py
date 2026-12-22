"""Conservative, shared query selection for embedding and replay."""

import json
import re
from enum import Enum
from random import Random
from urllib.parse import urlsplit

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import asof, stage0

KINDS = ("case_query", "turn_message", "tool_call", "ordinary_tool_call")


class Aside(Enum):
    CREDENTIAL_WORD = "credential_word"
    LINK = "link"
    SHELL = "shell"
    MIXED_RUN = "mixed_run"
    EMPTY = "empty"
    NOT_EMBEDDED = "not_embedded"
    KEPT_OUT = "kept_out"
    STRUCTURED = "structured"
    NOT_INCOMING = "not_incoming"


CREDENTIAL = re.compile(
    r"password|passwd|passphrase|passcode|pwd|secret|token|credential|bearer|cookie|auth(?:orization|(?=[\W_]|$))"
    r"|(?:api|access|private|secret|signing|ssh|encryption)[\W_]*key|-----BEGIN [^-\r\n]+-----",
    re.IGNORECASE,
)
URL = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s<>\"']+")
COMMANDS = ("curl", "wget", "ssh", "scp", "sftp", "rsync", "git", "npm", "npx", "pip", "pip3",
            "python", "python3", "docker", "kubectl", "psql", "mysql", "export", "chmod", "chown",
            "brew", "gh", "bash", "zsh", "apt-get", "openssl", "gcloud", "aws", "jq", "sed", "awk", "grep", "cmake")
SHELL = re.compile(
    r"(?m)^[ \t]*(?:\x60{3}|~{3}|\$ |% |sudo\s|(?:" + "|".join(COMMANDS) + r")(?:\s|$))"
    r"|(?m:^(?: {4}|\t))|\b[A-Za-z_][A-Za-z0-9_]*=\S|\w\s+-{1,2}\w| \| |&&|\$\("
)
DATE_TIME = re.compile(r"(?:\d{4}-\d{2}-\d{2}(?:[Tt]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
                       r"|\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)")
# Only a rooted path is a plain path: an unlabelled cloud secret may hold slashes too.
PATH = re.compile(r"(?:[A-Za-z]:|~|\.{1,2})?(?:[/\\][\w.~-]+)+[/\\]?")
NUMBER = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,}")  # a card or account number, grouped or not
MONO_RUN = re.compile(r"[^\W\d_]{24,}|\d{24,}")
PUNCTUATION = ".,;:!?\"'\x60()[]{}<>*"


def mixed_run(text):
    if NUMBER.search(text):
        return True
    for raw in text.split():
        run = raw.strip(PUNCTUATION)
        if not run:
            continue
        if DATE_TIME.fullmatch(run):
            continue
        if URL.fullmatch(run) or PATH.fullmatch(run):
            segments = re.split(r"[/\\]", run)
            if any(MONO_RUN.search(s) or (len(s) >= 16 and any(c.isalpha() for c in s)
                                         and any(c.isdigit() for c in s)) for s in segments):
                return True
            continue
        if MONO_RUN.search(run) or (len(run) >= 16 and any(c.isalpha() for c in run)
                                    and any(not c.isalpha() for c in run)):
            return True
    return False


def exclusion(text):
    if CREDENTIAL.search(text):
        return Aside.CREDENTIAL_WORD
    for match in URL.finditer(text):
        try:
            url = urlsplit(match.group())
            if url.username is not None or "?" in match.group() or "#" in match.group():
                return Aside.LINK
        except ValueError:
            return Aside.LINK
    if SHELL.search(text):
        return Aside.SHELL
    if mixed_run(text):
        return Aside.MIXED_RUN
    return None if text.strip() else Aside.EMPTY


def decoded(value):
    return json.loads(value, object_pairs_hook=stage0.unique) if isinstance(value, str) else value


def structured(text):
    try:
        value = json.loads(text) if isinstance(text, str) else text
    except RecursionError:
        return True
    except ValueError:
        return False
    blocks = value if isinstance(value, list) else [value]
    return any(isinstance(block, dict) and "type" in block for block in blocks)


def tool_allowlist(value):
    if not isinstance(value, dict):
        raise RehearsalError("tool arguments allowlist invalid")
    wrappers = value.get("$wrappers", {})
    keys = {"list_key", "name_key", "arguments_key"}
    if (not isinstance(wrappers, dict) or any(
            not isinstance(spec, dict) or spec.keys() != keys or
            not all(isinstance(v, str) and v for v in spec.values()) for spec in wrappers.values())
            or any(not isinstance(names, list) or not all(type(n) is str for n in names)
                   for name, names in value.items() if name != "$wrappers")):
        raise RehearsalError("tool arguments allowlist invalid")
    return value


def call_parts(name, args):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("invalid call")
    args = decoded(args)
    if not isinstance(args, dict):
        raise ValueError("invalid call")
    return name, args


def row_calls(raw, wrappers, counts):
    """Yield positions and well-formed calls; count malformed entries at either level."""
    try:
        calls = decoded(raw or "[]")
        if not isinstance(calls, list):
            raise ValueError("invalid calls")
    except (ValueError, RecursionError):
        counts["calls_malformed"] += 1
        return
    for j, call in enumerate(calls):
        try:
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError("invalid call")
            function = call.get("function", call)
            if not isinstance(function, dict):
                raise ValueError("invalid call")
            name, args = call_parts(function.get("name"), function.get("arguments"))
            spec = wrappers.get(name)
            inner = args.get(spec["list_key"]) if spec is not None else None
            if spec is not None and not isinstance(inner, list):
                raise ValueError("invalid wrapper")
        except (ValueError, RecursionError):
            counts["calls_malformed"] += 1
            continue
        if spec is None:
            counts["calls_seen"] += 1
            yield str(j), name, args
            continue
        for k, call in enumerate(inner):
            try:
                if not isinstance(call, dict):
                    raise ValueError("invalid inner call")
                name, args = call_parts(call.get(spec["name_key"]), call.get(spec["arguments_key"]))
            except (ValueError, RecursionError):
                counts["calls_malformed"] += 1
                continue
            counts["calls_seen"] += 1
            yield f"{j}.{k}", name, args


def tool_call_text(name, args, tool_args):
    """Build the exact replay text, or return its set-aside reason."""
    values, screened, checks = [], [], [exclusion(name)]
    allowed = tool_args.get(name, []) if name != "$wrappers" else []
    for key in allowed:
        if key not in args:
            continue
        value = args[key]
        scalar = (str, int, float, bool)
        if not (type(value) in scalar or isinstance(value, list) and all(type(v) in scalar for v in value)):
            checks.append(Aside.STRUCTURED)
            continue
        full = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        checks.extend((exclusion(key), exclusion(full)))
        if isinstance(value, list):
            checks.extend(exclusion(v) for v in value if isinstance(v, str))
        values.append(f"{key}={full[:200]}")
        screened.append(f"{key} {full[:200]}")
    text = " ".join([name, *values])[:800].strip()
    # Screen the finished summary too, with only the synthesized assignment
    # separators replaced by spaces. The actual query remains unchanged.
    checks.append(exclusion(" ".join([name, *screened])[:800]))
    for reason in Aside:
        if reason != Aside.EMPTY and reason in checks:
            return reason
    return text


def call_counts():
    return dict(calls_seen=0, calls_malformed=0)


def ordinary_calls(conn, turn, tool_args, keep_out, *, seed, calls_per_turn):
    """Choose calls within this turn in store order; return (id, row, text or Aside) and counts."""
    counts = dict(**call_counts(), turns_without_calls=0)
    rows = conn.execute(
        "SELECT a.store_id, a.tool_calls FROM messages a JOIN messages t ON t.store_id = ? "
        "WHERE t.role = 'user' AND a.session_id = t.session_id AND a.role = 'assistant' AND a.store_id > t.store_id "
        "AND a.store_id < COALESCE((SELECT MIN(store_id) FROM messages WHERE session_id=t.session_id "
        "AND role='user' AND store_id>t.store_id), 9223372036854775807) ORDER BY a.store_id", (turn,))
    calls = [(f"{row}:{pos}", row, name, args) for row, raw in rows
             for pos, name, args in row_calls(raw, tool_args.get("$wrappers", {}), counts)]
    counts["turns_without_calls"] = int(not calls)
    rng = Random(f"{seed}:{turn}")
    chosen = sorted(rng.sample(range(len(calls)), min(calls_per_turn, len(calls))))
    return [(public_id, row, Aside.KEPT_OUT if kept(turn, keep_out) or kept(row, keep_out)
             else tool_call_text(name, args, tool_args)) for public_id, row, name, args in (calls[i] for i in chosen)], counts


def kept(row, keep_out):
    return any(first <= row <= last for first, last in keep_out)


def whole_case_kept(case, keep_out):
    rows = [case["turn"], *([case["act"]] if "act" in case else [])]
    for key in ("sources", "old", "new", "rule"):
        rows.extend(case.get(key, []))
    return any(kept(row, keep_out) for row in rows)


def collect_selection(conn, cases, sample, keep_out, tool_args, *, seed=0, calls_per_turn=3):
    """Return (kind, public id, row id, text or Aside) items and per-kind call counts."""
    tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    items = {}
    counts = {"tool_call": call_counts(), "ordinary_tool_call": dict(**call_counts(), turns_without_calls=0)}

    def row(i):
        if asof.sqlite_int(i):
            return conn.execute("SELECT role, content, tool_calls FROM messages WHERE store_id=?", (i,)).fetchone()
        return None

    def add(kind, i, row_id, value, *, summary=False):
        if isinstance(value, str) and not summary:
            value = exclusion(value) or value.strip()
        key = kind, str(i)
        if items.get(key, (None, None))[1] != Aside.KEPT_OUT:
            items[key] = row_id, value

    def incoming(i, stored):
        if kept(i, keep_out):
            return Aside.KEPT_OUT
        if not stored or stored[0] != "user":
            return Aside.NOT_INCOMING
        if not stage0.embedded_row(conn, tables, i):
            return Aside.NOT_EMBEDDED
        if structured(stored[1]):
            return Aside.STRUCTURED
        return stored[1] or ""

    for i, case in enumerate(cases):
        turn = case["turn"]
        withheld = whole_case_kept(case, keep_out)
        stored = row(turn)
        if case["cohort"] in ("fact", "superseded", "no_answer"):
            query = case.get("question")
            add("case_query", i, None if query is not None else turn,
                Aside.KEPT_OUT if withheld else incoming(turn, stored) if query is None else query)
            continue
        add("turn_message", turn, turn, Aside.KEPT_OUT if withheld else incoming(turn, stored))
        if case["trigger"] != "tool_call":
            continue
        act = case["act"]
        called = row(act)
        if not called or called[0] != "assistant":
            continue
        for pos, name, args in row_calls(called[2], tool_args.get("$wrappers", {}), counts["tool_call"]):
            add("tool_call", f"{i}:{pos}", act,
                Aside.KEPT_OUT if withheld else tool_call_text(name, args, tool_args), summary=True)
    for turn in sample:
        add("turn_message", turn, turn, incoming(turn, row(turn)))
        calls, stats = ordinary_calls(conn, turn, tool_args, keep_out, seed=seed, calls_per_turn=calls_per_turn)
        for key, count in stats.items():
            counts["ordinary_tool_call"][key] += count
        for public_id, row_id, value in calls:
            add("ordinary_tool_call", public_id, row_id, value, summary=True)
    return [(kind, i, row_id, value) for (kind, i), (row_id, value) in items.items()], counts


def selection(conn, cases, sample, keep_out, tool_args, *, seed=0, calls_per_turn=3):
    items, _ = collect_selection(conn, cases, sample, keep_out, tool_args, seed=seed, calls_per_turn=calls_per_turn)
    return [(kind, i, value) for kind, i, _, value in items]
