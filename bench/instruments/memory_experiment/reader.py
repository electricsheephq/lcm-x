"""D6: the reader. A route answers one case in a fresh session; the gate serves the arm's tools at T.

A route fills one stateless method: it gets the prompt, the arm's tool list and the whole exchange so far, and
returns either one tool call or the final reply, with what it reports as usage. A session route (R1) instead runs
the whole case in one session whose tool server is this gate (``gate_server``), and the same ``Gate.turn`` decides
every call in both. The route runs outside the clock
at T; only the gate's tool calls run inside it. The gate refuses at the call any tool the arm does not have and
says which it has; the loop tells the reader before its last call that it must answer, and stops at 20 calls. A
failure of the route (an error, a reply that is not a step, a step over its time limit) is the run's outcome,
never an answer."""

import json
import math
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256

from bench.instruments.exact_rerun_rehearsal.read import REASONS
from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from . import clock
from .meaning import LOAD_SECONDS, UNKNOWN, searched, waited
from .prompt import SETUPS

LIMIT = 20
STEP_SECONDS, GRACE = 600.0, 10.0  # the time a route may take for one step; the time it gets to end after cancel()
SESSION_SECONDS = 1200.0  # the time a session route may take for a whole case and arm (R8)
LEFT = "left-by-command-line.jsonl"  # private, in the run folder: where a command line may have left files
CAP = 8_000  # tokens of one tool answer, in every arm; a longer answer is cut and says how to get the rest
NAMES = ("scripted", "claude-p")  # the reader routes a run may name; there is no default
HITS, LINE = 200, 400  # arm G's search: the most hits of one call (lcm_grep's cap; default 10), characters of a hit
TIME = {"type": ["number", "string"], "description": "Unix seconds or ISO 8601 with a zone; only records of this "
                                                     "time or {} it."}
SEARCH = {"name": "search", "description": (
    "Finds the records of a fixed export of this store (each message with its calls, each summary with its "
    "sources, each saved tool output) that hold every word of the query, in any order, ignoring case; newest "
    f"first, at most limit (default 10, at most {HITS}). time_from and time_to bound their time (a message's: "
    "its event time; a summary's: the span it covers, which must overlap); page back with an earlier time_to. Each "
    "hit starts with the record's id, time, session, conversation and source and shows up to "
    f"{LINE} characters around a word; 'total' counts every record that matched."),
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Words to find."},
        "limit": {"type": "integer", "description": f"Hits to return, 1 to {HITS} (default 10)."},
        "time_from": {**TIME, "description": TIME["description"].format("after")},
        "time_to": {**TIME, "description": TIME["description"].format("before")}}, "required": ["query"]},
    "annotations": {"readOnlyHint": True}}
READ = {"name": "read", "description": (
    "Returns one record of the export in full by its id ('message 12', 'summary 3' or 'saved <name>'), within "
    "max_tokens (default 4000); page with content_offset."),
    "inputSchema": {"type": "object", "properties": {
        "id": {"type": "string"}, "max_tokens": {"type": "integer", "description": "Token budget (default 4000)."},
        "content_offset": {"type": "integer", "description": "Character offset to start from."}}, "required": ["id"]},
    "annotations": {"readOnlyHint": True}}
USAGE = ("input_tokens", "cached_tokens", "output_tokens", "retries")
# What a session route reports besides USAGE: the provider's count of the first request (R8, beside the harness's own
# count of the prompt), a session whose provider gave no usage, the sessions it took, and a reply that quotes the
# working folder's random name, which only the command line's own added text holds (R10.2; counted, never replaced),
# a session failed for a call outside the arm's list (R11.1), and a session the model refused (its own failure).
SESSION_COUNTS = ("provider_prompt_tokens", "usage_unknown", "usage_malformed", "sessions", "folder_quoted",
                  "outside_list", "model_refusals")
# Set-up V: how many of a session's recalls searched by meaning, and whether its tool process had no vectors or one of
# its recalls ran without them (1; the session has failed).
MEANING = ("searches_by_meaning", "without_vectors")
OUTCOMES = ("reply", "call limit", "room used up", "route error", "bad reply", "timeout", "tried call")
LAST_CALL = "Answer now: at most one more tool call will run, and after it you must answer."
NO_CALL = "Answer now: no tool call is left."
# What a cut answer names, in this order, when the tool takes it: only what that tool really takes.
PAGING = ("query", "limit", "time_from", "time_to", "max_tokens", "content_offset", "source_offset", "source_limit",
          "after_store_id", "cursor")
CUT = "\n[cut at {cap} tokens: the answer goes on{how}]"
ROOM_UP = "The room for tool answers is used up: answer now."
TOO_BIG = "This call does not fit the room left for tool answers: answer now."
OMITTED = "[omitted]"  # fixed serialized cost, independent of an arbitrary refused tool name
MIN_ANSWER = 400  # tokens a cap must leave beside its note: a tool's own fields, then some content


def cut_note(cap, definition):
    """The note of an answer cut at ``cap``: how to get the rest, naming only arguments the tool takes."""
    taken = [name for name in PAGING if name in (definition or {}).get("inputSchema", {}).get("properties", {})]
    return CUT.format(cap=cap, how=f"; ask again with other {', '.join(taken)} for the rest" if taken else "")


def check_cap(cap):
    """A cap must hold the longest cut-off note and enough answer that following its advice reaches content (a
    tool's own fields come before the content); else the run is refused at the start."""
    from .prompt import count

    longest = count(CUT.format(cap=cap, how=f"; ask again with other {', '.join(PAGING)} for the rest"))
    if cap < longest + MIN_ANSWER:
        raise RehearsalError(f"the cap on one tool answer ({cap} tokens) does not hold its own cut-off note "
                             f"({longest} tokens) and {MIN_ANSWER} tokens of answer")


def refusal_text(names):
    return TOO_BIG + " The tools are: " + ", ".join(names)


def margin():
    """Reserve the real serialized cost of the longest possible refused exchange."""
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.mcp_reader import tool_definitions

    from .prompt import count

    choices = ([SEARCH, READ], tool_definitions(set(), LCMConfig()))
    return max(count(json.dumps({"name": OMITTED, "arguments": {},
                                 "result": refusal_text([d["name"] for d in definitions]), "refused": refused,
                                 "notice": notice}))
               for definitions in choices for refused in (False, True) for notice in (NO_CALL, LAST_CALL))


def check_seconds(seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= threading.TIMEOUT_MAX:
        raise RehearsalError("the time limit of a step must be finite, positive and supported by threading")


def check_spacing(spacing):
    if type(spacing) not in (int, float) or not math.isfinite(spacing) or spacing < 0:
        raise RehearsalError("the spacing between sessions must be a finite number of seconds, zero or more")


def check_tokens(window, reserve):
    if type(window) is not int or type(reserve) is not int or window <= 0 or reserve < 0:
        raise RehearsalError("the window must be a whole number of tokens above zero, the reserve zero or more")


def check_room(answers):
    """The set-aside must hold at least that entry, so that no call can pass it; else the run is refused."""
    if answers <= margin():
        raise RehearsalError(f"the room for tool answers ({answers} tokens) does not hold one refused call "
                             f"({margin()} tokens)")


SHORTFALLS = (*sorted(REASONS), "a search cut short", "an error", "another reason")  # what an answer reports, by reason


def shortfalls(text):
    """(whether an answer of the product's tools ended at its own time limit, the other shortfalls it reports)."""
    try:
        found = json.loads(text)
    except (ValueError, RecursionError):
        return False, []
    if not isinstance(found, dict):
        return False, []
    late = found.get("timeout") is True
    named = found.get("degraded_reason") if found.get("degraded") else None
    reasons = [reason if reason in REASONS else "another reason" for reason in
               (named.split("; ") if isinstance(named, str) and named else ["another reason"] if found.get("degraded") else [])]
    return late, reasons + ["a search cut short"] * bool(found.get("partial")) + ["an error"] * ("error" in found and not late)


def unwrap(text):
    """An LCM-X answer without the store reader's envelope (``mcp_reader.StoreReader.envelope``: the store's id
    and the reader's flags put before the product's own JSON), so that every arm's answers are the tools' own
    text and are charged alike. The product's bytes follow the envelope unchanged; anything else is kept."""
    decoder, head = json.JSONDecoder(), '{"store_uuid": '
    try:
        if not text.startswith(head):
            return text
        _, at = decoder.raw_decode(text, len(head))
        if not text.startswith(', "reader": ', at):
            return text
        _, at = decoder.raw_decode(text, at + len(', "reader": '))
        rest = text[at:]
        if rest == "}":
            return "{}"
        if rest.startswith(', "result": '):
            value, end = decoder.raw_decode(text, at + len(', "result": '))
            return value if text[end:] == "}" and isinstance(value, str) else text
        return "{" + rest[2:] if rest.startswith(", ") else text
    except ValueError:
        return text


class ProviderStop(RuntimeError):
    """A provider failure stops the invocation, never an arm's settled result."""
    launched = True  # False where the stop came before its session was launched
    outcome = "provider stop"  # the word of its session among the abandoned ones (a route stop has its own)

    def __init__(self, details):
        self.details, self.kind = details, "reader"
        super().__init__("provider refused or failed a request" +
                         "".join(f"; {key} {value}" for key, value in details.items()) +
                         "; run the same command to continue the run")


MEMORY_PRESSURE = "memory pressure"  # the audit's word for the stop of --memory-pressure-gate


class MemoryPressure(ProviderStop):
    """--memory-pressure-gate: the system's memory pressure was not normal for the whole wait before a session; the
    run stops as at a provider stop, with its own word, and the same command does the case in work again whole."""
    launched = False
    code, line = 76, ("memory experiment stopped: the system's memory pressure was not normal for 600 seconds before "
                      "a session; run the same command to continue the run")

    def __init__(self):
        super().__init__({"error": MEMORY_PRESSURE})


NO_VECTORS = "no vectors"  # the audit's word for the stop after a session of set-up V without vectors


class VectorStop(ProviderStop):
    """A session of set-up V had no vectors, or did not show them, or one of its recalls ran without them: no block that keeps such a session
    passes the check, so the run stops as at a provider stop, with its own word, and the same command does the case in
    work again whole."""
    code, outcome = 79, "route error"
    line = ("memory experiment stopped: a session of set-up V had no vectors, did not show that it had them, or had a recall "
            "without them; check the local model's folder, then run the same command to continue the run")

    def __init__(self, usage):
        super().__init__({"error": NO_VECTORS})
        self.usage = usage


# The words of a route stop: the check of the first message that failed (or another model's message), never a value.
ROUTE_WORDS = ("provider", "model", "key source", "permission", "tools", "servers", "working folder", "memory folder",
               "settings", "fields", "program")


class RouteStop(ProviderStop):
    """Evidence that a session did not run on the approved route (this command line, this model, this provider): a
    first message that fails its proof, a message of another model, or a program that changed since the login check
    (then nothing was launched). The run stops there and launches nothing more; the same command does the case in
    work again whole. Counted apart from the provider stops."""
    code, outcome = 78, "route stop"

    def __init__(self, word):
        self.launched = word != "program"
        self.word, self.line = word, (f"memory experiment stopped: a session did not prove the approved route "
                                      f"({word}); run the same command to continue the run once the route is right")
        super().__init__({"error": word})
        self.args = (self.line,)


class ExportTooLarge(RuntimeError):
    """--max-export-bytes: a moment's export is larger than the limit; the run stops before any session."""

    code = 77

    def __init__(self, size, limit):
        self.line = f"memory experiment stopped: a moment's export is {size} bytes, over the limit of {limit} bytes"
        super().__init__(self.line)


class Stuck(RuntimeError):
    """A route did not end within its grace time after cancel(): the run stops, and the same command continues."""


class StuckRun(Stuck, RehearsalError):
    """The run stopped because a child's process group was not proven gone; the command exits as "stuck"."""


@dataclass
class Step:
    """What a route returns: one tool call (``name`` and ``arguments``) or the final ``reply``."""
    name: str | None = None
    arguments: dict = field(default_factory=dict)
    reply: str | None = None
    usage: dict = field(default_factory=dict)  # USAGE, as the route reports it


class Route:
    """The interface a reader route fills. ``name`` comes from ``NAMES``; there is no default route. A route that
    fails may raise an error with a ``usage`` dict: its tokens are counted."""
    name = ""

    def step(self, prompt, tools, exchange):
        raise NotImplementedError

    def cancel(self):
        """Called when a step is over its time limit: the step must end soon after."""

    def fingerprint(self):
        """What the route is (a real one: its model id and settings); a continued run must find the same."""
        raise NotImplementedError

    def setting(self):
        """Of the fingerprint, what the runs of one test share and a public record may hold: no login."""
        return self.fingerprint()

    def login(self, test):
        """Whether two runs of one test had the same login, told without naming it; None for a route without one."""
        return None


class SessionRoute(Route):
    """A route that runs one whole case and arm in one session (R1): the model calls the gate's tools itself, in a
    tool server the route starts, until it answers. ``session(prompt, tools, spec, seconds)`` returns a
    ``SessionResult``; ``cancel()`` must end a session soon after."""

    def step(self, prompt, tools, exchange):
        raise RehearsalError("a session route answers a whole case, not one step")

    def session(self, prompt, tools, spec, seconds):
        raise NotImplementedError


@dataclass
class SessionResult:
    """What a session route returns. ``outcome`` is one of OUTCOMES; ``log`` holds the gate's entries in the order of
    its calls; ``exchange`` the calls as the model made them (scanned, R9); ``usage`` USAGE and SESSION_COUNTS."""
    outcome: str
    reply: str | None = None
    exchange: list = field(default_factory=list)
    log: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    gate: dict = field(default_factory=dict)  # the gate's own counters at the end: calls, refused, bytes, seconds
    requests: int = 0
    request_bytes: int = 0
    cause: str | None = None  # private, scanned


class ScriptedReader(Route):
    """A route for tests. It sees only what a real route sees: the first rule whose question is the prompt's and
    whose optional ``if`` text appears in the prompt or the tool names gives the steps, one per request."""
    name = "scripted"

    def __init__(self, rules):
        self.rules = rules

    def step(self, prompt, tools, exchange):
        seen = prompt.system + prompt.user + " ".join(tool["name"] for tool in tools)
        steps = next((rule["steps"] for rule in self.rules if prompt.user.endswith(rule["question"])
                      and rule.get("if", "") in seen), [{"reply": ""}])
        item = steps[min(len(exchange), len(steps) - 1)]
        if "raise" in item:
            raise RuntimeError("scripted route failure")
        if "reply" in item:
            return Step(reply=item["reply"], usage={"input_tokens": len(prompt.user) // 4, "output_tokens": 1})
        return Step(name=item["call"], arguments=item.get("arguments", {}), usage={"input_tokens": 1})

    def fingerprint(self):
        return sha256(json.dumps(self.rules, sort_keys=True).encode("utf-8")).hexdigest()


class Gate:
    """The arm's tools on one moment, at T."""

    def __init__(self, arm_name, moment, reader=None, records=None, *, cap=CAP, budget=None):
        from .prompt import ANSWERS

        self.arm, self.moment, self.reader = SETUPS[arm_name], moment, reader
        self.records = records or []
        check_cap(cap)
        self.cap, self.budget = cap, ANSWERS if budget is None else budget
        check_room(self.budget)
        self.calls, self.refused, self.bytes, self.seconds, self.used = 0, 0, 0, 0.0, 0
        self.by_meaning, self.without = 0, False  # set-up V: recalls over vectors; one ran without them
        self.late, self.short = 0, {}  # answers that ended at the product's time limit; other shortfalls, by reason
        self.full = self.elided = False  # the room for tool answers is used up; a call itself did not fit
        self.margin = margin()  # kept free until the end, so that a call that does not fit is still answered
        self.log = []  # every request and every tool call, with its size and time (private)

    @property
    def definitions(self):
        from hermes_lcm.mcp_reader import tool_definitions

        if not self.arm.tools:
            return []
        return [SEARCH, READ] if self.arm.search else tool_definitions(set(), self.moment.config())

    def names(self):
        return [tool["name"] for tool in self.definitions]

    def call(self, name, arguments):
        """One call; returns (text, refused). A tool the arm does not have is refused here, not only left out. The
        call itself (its name, its arguments, a notice) is charged to the room for tool answers too; a call that
        does not fit runs no tool and is answered "answer now", its arguments left out of the exchange."""
        from .prompt import count

        self.calls += 1
        frame = count(json.dumps({"name": name, "arguments": arguments, "result": "", "refused": False,
                                  "notice": LAST_CALL}))
        refused = name not in self.names()
        if self.used + frame > self.budget - self.margin:
            self.full = self.elided = True
            self.used += self.margin
            self.refused += refused
            text = refusal_text(self.names())
            self.bytes += len(text.encode("utf-8"))
            return text, refused
        self.used += frame
        if refused:
            self.refused += 1
            text = json.dumps({"error": f"tool {name} is not available; " + (
                f"the tools are: {', '.join(self.names())}" if self.arm.tools else "there is none")})
        else:
            started, cut = time.monotonic(), False
            with clock.at(self.moment.t_time):
                if not self.arm.search:
                    text = unwrap(self.reader.call(name, arguments)[0])
                    if self.arm.vectors and name == "lcm_recall":
                        kind, cut = searched(text, self.reader.config.recall_query_timeout_s, time.monotonic() - started)
                        self.by_meaning += kind == "by meaning"
                        self.without |= kind == "without"
                    late, reasons = shortfalls(text)  # of the whole answer, before the cap cuts it
                    self.late += late or cut
                    for reason in reasons:
                        self.short[reason] = self.short.get(reason, 0) + 1
                else:
                    text = (search if name == "search" else read)(self.records, arguments)
            self.seconds += time.monotonic() - started
        return self.hold(text, name), refused

    def hold(self, text, name=None):
        """One answer under the cap, and all answers of the case under the room set aside for them."""
        from hermes_lcm.tools import _truncate_text_to_token_budget

        from .prompt import count

        if count(text) > self.cap:
            note = cut_note(self.cap, next((d for d in self.definitions if d["name"] == name), None))
            text = _truncate_text_to_token_budget(text, self.cap - count(note))[0] + note
        if self.used + count(json.dumps(text)) > self.budget - self.margin:
            self.full, text = True, ROOM_UP
        self.used += count(json.dumps(text))
        self.bytes += len(text.encode("utf-8"))
        return text

    def turn(self, name, arguments):
        """One call as the reader makes it, the same in both routes (the scripted loop and the gate's tool server):
        ``(entry, None)`` with the exchange entry, or ``(None, outcome)`` when the call ends the case: past the
        limit of calls, or after the reader was told that the room is used up. Each call run is logged; of a name not in
        the list, only that it was refused (R10.9)."""
        if self.calls >= LIMIT:
            return None, "call limit"
        if self.full:  # it was told that the room for tool answers is used up, and called again
            return None, "room used up"
        called = time.monotonic()
        text, refused = self.call(name, arguments)
        self.log.append({"tool": None if refused else name, "bytes": len(text.encode("utf-8")), "refused": refused,
                         "seconds": round(time.monotonic() - called, 3)})
        done = {"name": name, "arguments": arguments, "result": text, "refused": refused}
        if self.elided:  # the call alone did not fit: it ran no tool, and no request carries its arguments
            done.update(name=OMITTED, arguments={})
            self.elided = False
        if self.calls >= LIMIT - 1 or not self.arm.tools:  # the reader learns before its last call that it must answer
            done["notice"] = NO_CALL if self.calls >= LIMIT or not self.arm.tools else LAST_CALL
        return done, None

    def counters(self):
        return {"tool_calls": self.calls, "refused": self.refused, "tool_bytes": self.bytes,
                "tool_seconds": round(self.seconds, 3), "tool_timeouts": self.late, "shortfalls": dict(self.short),
                **({MEANING[0]: self.by_meaning} if self.arm.vectors else {})}


def _hit(record, text, at):
    start = max(0, min(at - LINE // 2, len(text) - LINE))
    return (f"{record['id']} · {record['time']} · {record['session']} · conversation {record.get('conversation')} · "
            f"source {record.get('source')}: {' '.join(text[start:start + LINE].split())}")


def _moment(value):
    """A time bound as lcm_grep takes it: Unix seconds (a number or a numeric string) or ISO 8601 with a zone."""
    from datetime import datetime

    if value is None or type(value) in (int, float):
        return value
    if not isinstance(value, str):
        raise ValueError(value)
    try:
        return float(value)
    except ValueError:
        when = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if when.tzinfo is None:
            raise ValueError(value) from None
        return when.timestamp()


def search(records, arguments):
    """Arm G's search: every word of the query in a record, any order, newest first, with a limit and a time
    window, as lcm_grep has them (and, like it, no offset: it pages by the time bound)."""
    query = arguments.get("query") if isinstance(arguments, dict) else None
    words = query.casefold().split() if isinstance(query, str) else []
    if not words:
        return json.dumps({"error": "query must hold a word"})

    def number(key, default, low, high):
        value = arguments.get(key, default)
        return min(high, max(low, value)) if type(value) is int else default

    limit = number("limit", 10, 1, HITS)
    try:
        bounds = [_moment(arguments.get(key)) for key in ("time_from", "time_to")]
    except ValueError:
        return json.dumps({"error": "time_from and time_to are Unix seconds or ISO 8601 with a zone"})
    hits, total = [], 0
    for record in records:  # the export is newest first
        span = record.get("span") or [record["time"]] * 2  # a summary matches when its span overlaps the window
        low, high = (value if type(value) in (int, float) else None for value in span)
        if (bounds[0] is not None and (high is None or high < bounds[0])) or \
                (bounds[1] is not None and (low is None or low > bounds[1])):
            continue
        text = record["text"]
        folded = text.casefold()
        if not all(word in folded for word in words):
            continue
        total += 1
        if total <= limit:
            at, original = folded.find(words[0]), 0
            for original, char in enumerate(text):
                at -= len(char.casefold())
                if at < 0:
                    break
            hits.append(_hit(record, text, original))
    return json.dumps({"hits": hits, "total": total, "has_more": total > len(hits)})


def read(records, arguments):
    """Arm G's reader: one record in full, within the same token budget and paging as lcm_expand."""
    from hermes_lcm import tools

    wanted = arguments.get("id") if isinstance(arguments, dict) else None
    record = next((r for r in records if r["id"] == wanted), None) if isinstance(wanted, str) else None
    if record is None:
        return json.dumps({"error": f"no record {wanted}"})
    max_tokens = tools._parse_positive_int(arguments.get("max_tokens", 4000), 4000)
    offset = tools._parse_non_negative_int(arguments.get("content_offset", 0), 0)
    return json.dumps({"id": record["id"], "time": record["time"], "session": record["session"],
                       "conversation": record.get("conversation"), "source": record.get("source"),
                       **tools._slice_content_for_response(record["text"], max_tokens, offset)})


class _Interrupts:
    """No asynchronous interrupt anywhere in a run. One handler, installed on the main thread for the whole ``chain``
    command (or one direct call of ``ask_session``, ``_bounded``, ``ClaudeJudge.mark``) and put back at its end, ONLY
    counts SIGINT. Every wait of the main thread polls the count; a counted interrupt is handled there, synchronously
    and once (cancel, the child's stop sequence, its group proven gone by ``Child.wait``), then ``end`` raises
    ``KeyboardInterrupt``: the one place an interrupt ends a run. ``Stuck`` goes first when the proof fails. The
    ``chain`` command never puts the old handler back (``keep``); for a direct call, an interrupt in the instant after
    the caller's handler is back is the caller's own and cannot be held: it may replace the call's outcome."""

    def __init__(self):
        self.count, self.depth, self.previous, self.ran = 0, 0, None, None

    def _handler(self, signum, frame):  # counts, nothing else: the main thread may be anywhere when it runs
        self.count += 1

    @contextmanager
    def installed(self, keep=False):
        """The counting handler over whatever was there (main thread, outermost only), put back exactly at the end."""
        main = threading.current_thread() is threading.main_thread()
        outer = main and self.depth == 0
        if outer:
            self.count = 0  # before the handler is in: one it counts at once is never reset
            self.previous = signal.signal(signal.SIGINT, self._handler)
        self.depth += main
        try:
            yield
        finally:
            self.depth -= main
            if outer and not keep:  # signal.signal first runs a handler already due: one before this is counted
                try:
                    signal.signal(signal.SIGINT, signal.SIG_DFL if self.previous is None else self.previous)
                except KeyboardInterrupt:  # one right after: the call's outcome is set; it is counted, never lost
                    self.count += 1

    @contextmanager
    def counted(self):
        """A call's outcome: ``Stuck`` as it is; else, with an interrupt counted (up to the handler's restoring),
        ``KeyboardInterrupt`` from ``end``, also after a normal return, when its child is gone; else as it ended."""
        main = threading.current_thread() is threading.main_thread()
        if main:
            self.ran = None  # what the call's session ran (``ran``): a late interrupt counts it apart
        with self.installed():
            try:
                yield
            except (Stuck, KeyboardInterrupt):
                raise
            except BaseException as error:  # held past the handler's restoring: a count up to there is looked at
                caught = error
            else:
                caught = None
        if main and self.count:
            stop = {"usage": getattr(caught, "usage", None) or (self.ran or {}).get("usage"),
                    "outcome": caught.outcome} if isinstance(caught, ProviderStop) else {}
            self.end(caught, **{**(self.ran or {}), **stop})
        if caught is not None:
            raise caught

    def pending(self):  # only inside a region: a count left by an earlier call is never read
        return bool(self.count) and self.depth > 0 and threading.current_thread() is threading.main_thread()

    def end(self, cause=None, usage=None, outcome="interrupted"):
        """The one place a run ends by an interrupt, reached only after the child's group is proven gone."""
        error = KeyboardInterrupt()  # it carries the usage of a session that ran: counted apart
        error.usage, error.outcome = usage, outcome
        raise error from cause

    def wait(self, done, seconds):
        """A short polling wait for ``done`` on the main thread: True when it is set; False at ``seconds`` or as
        soon as an interrupt is counted."""
        left = seconds
        for _ in range(max(1, math.ceil(seconds / POLL))):  # a count of slices, not a clock loop
            if done.wait(min(POLL, max(0.0, left))):
                return True
            left -= POLL
            if self.pending():
                return False
        return done.is_set()


INTERRUPTS = _Interrupts()
POLL = 0.05  # how often a wait of the main thread looks at the count, and an interrupt's cleanup cancels again


def _cancel_and_wait(route, done, grace=None):
    """An interrupt's cleanup: cancel again every ``POLL`` (a cancel before the route registered its child is lost)
    until the worker is done, within one budget; interrupts counted meanwhile change nothing."""
    deadline = time.monotonic() + max(GRACE if grace is None else grace, getattr(route, "cleanup_grace", 0.0))
    while time.monotonic() < deadline:
        route.cancel()
        if done.wait(min(POLL, max(0.0, deadline - time.monotonic()))):
            return
    getattr(route, "force_stop", lambda: None)()
    raise Stuck("the route did not finish interrupt cleanup within its budget")


def _wait_worker(route, done, held, seconds, grace):
    """The main thread's wait for a route's worker, polling. A counted interrupt is handled here: the session is
    cancelled and waited for (its child's group proven gone by its ``Child.wait``), then ``end``; the worker's
    ``Stuck`` goes first. On time out the route is cancelled and gets ``grace``. Returns (timed out, the worker's
    outcome, None while not done): published in one assignment and read here once, nothing falls between two looks."""
    ended = INTERRUPTS.wait(done, seconds)
    if not ended and not INTERRUPTS.pending():
        route.cancel()
        INTERRUPTS.wait(done, max(grace, getattr(route, "cleanup_grace", 0.0)))
    if INTERRUPTS.pending():
        _cancel_and_wait(route, done)
    box = held.get("out")  # the one read of the worker's outcome
    if box is not None and "stuck" in box:
        raise box["stuck"]
    if box is not None:  # what ran, a provider's stop too, for an interrupt handled from here to the call's end
        got = box.get("result", box.get("step", box.get("provider")))
        INTERRUPTS.ran = {"usage": getattr(got, "usage", box.get("error")) or {}, "outcome": getattr(
            got, "outcome", "provider stop" if "provider" in box else "interrupted")}
        if INTERRUPTS.pending():  # a worker not done is the caller's: stuck, never an interrupt's end
            INTERRUPTS.end(box.get("provider"), **INTERRUPTS.ran)  # a stop leaving: its cause, counted as one
    return not ended, box


@INTERRUPTS.counted()
def _bounded(route, prompt, tools, exchange, seconds, grace):
    """One step within ``seconds``: (step, outcome, usage). On time out the route is cancelled and the step must end
    within ``grace``, before anything else runs at T; else ``Stuck``."""
    held, done, started = {}, threading.Event(), time.monotonic()

    def run():
        box = {}
        try:
            box["step"] = route.step(prompt, tools, exchange)
        except Stuck as error:
            box["stuck"] = error
        except Exception as error:  # noqa: BLE001 - a route failure is this run's outcome
            box["error"], box["cause"] = getattr(error, "usage", None), f"{type(error).__name__}: {error}"
            box["late"] = time.monotonic() - started > seconds  # the clock decides first: a late failure is a timeout
        finally:
            held["out"] = box  # the whole outcome, and that it is done, in one assignment
            done.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    timed_out, box = _wait_worker(route, done, held, seconds, grace)
    if timed_out:
        if box is None:  # not done
            getattr(route, "force_stop", lambda: None)()
            raise Stuck("a route did not end after its time limit; run the same command again to continue")
        late = box.get("step").usage if isinstance(box.get("step"), Step) else box.get("error")
        return None, "timeout", late if isinstance(late, dict) else {}
    if "error" in box:
        return None, "timeout" if box.get("late") else "route error", box["error"] if isinstance(box["error"], dict) else {}
    step = box.get("step")
    usage = step.usage if isinstance(step, Step) and isinstance(step.usage, dict) else {}
    valid = isinstance(step, Step) and isinstance(step.usage, dict) and (
        isinstance(step.reply, str) or (step.reply is None and isinstance(step.name, str)
                                         and isinstance(step.arguments, dict)))
    return (step, None, usage) if valid else (None, "bad reply", usage)


def ask(route, prompt, gate, *, step_seconds=STEP_SECONDS, grace=None, alike=False):
    """One case on one arm: the loop of requests and tool calls. Returns the outcome, the reply, the exchange
    (private) and the counts (public); ``gate.log`` keeps each request and each call (private). Every request is
    counted, a failed one too, with the tokens the route reports for it. ``alike``: the run asks set-up S, and a case
    that ends with an empty reply after a call has the same outcome in every set-up."""
    exchange, counts = [], {"requests": 0, "request_bytes": 0, "seconds": 0.0, **dict.fromkeys(USAGE, 0)}
    started = time.monotonic()
    outcome, reply = "route error", None
    tools = gate.definitions
    while True:
        size = len((prompt.system + prompt.user + json.dumps(tools) + json.dumps(exchange)).encode("utf-8"))
        counts["requests"] += 1
        counts["request_bytes"] += size
        asked = time.monotonic()
        step, failed, reported = _bounded(route, prompt, tools, [dict(entry) for entry in exchange], step_seconds,
                                          GRACE if grace is None else grace)
        usage = {key: value for key in USAGE if type(value := reported.get(key, 0)) is int and value >= 0}
        for key, value in usage.items():
            counts[key] += value
        entry = {"request_bytes": size, "seconds": round(time.monotonic() - asked, 3), **usage}
        if failed:
            gate.log.append({**entry, "failed": failed})
            outcome = failed
            break
        gate.log.append(entry)
        if step.reply is not None:
            outcome, reply = ("tried call", None) if alike and exchange and not step.reply.strip() else ("reply", step.reply)
            break
        done, stop = gate.turn(step.name, step.arguments)
        if stop:
            outcome = stop if gate.arm.tools else "tried call"
            break
        exchange.append(done)
    counts.update(seconds=round(time.monotonic() - started, 3), **gate.counters())
    return outcome, reply, exchange, counts


@INTERRUPTS.counted()
def ask_session(route, prompt, spec, *, seconds=SESSION_SECONDS, grace=None, interval=None):
    """One case on one arm through a session route (R1): the same returns as ``ask``, the gate's log taken from its
    tool server. The route ends a session over ``seconds`` itself; one that has not ended ``grace`` later is
    cancelled, and one that still does not end stops the run (``Stuck``). The route's pause between sessions comes
    before the clock starts: it is in no limit and in no reported time. What a call of set-up V waited for its model is
    beyond ``seconds``, too: the route adds it to its own limit, and this one leaves room for the most it can be."""
    getattr(route, "pause", lambda: None)()
    if INTERRUPTS.pending():  # nothing runs yet: an interrupt in the pause ends the call at once, set up, no tokens
        INTERRUPTS.end(usage={})
    if interval is not None:
        interval.append(time.time())
    held, started, done = {}, time.monotonic(), threading.Event()

    def run():
        box = {}
        try:
            box["result"] = route.session(prompt, spec["definitions"], spec, seconds)
        except ProviderStop as error:
            box["provider"] = error
        except Stuck as error:
            box["stuck"] = error
        except Exception as error:  # noqa: BLE001 - a route failure is this run's outcome
            box["error"], box["cause"] = getattr(error, "usage", None), f"{type(error).__name__}: {error}"
            box["late"] = time.monotonic() - started > seconds  # the clock decides first: a late failure is a timeout
        finally:
            held["out"] = box  # the whole outcome, and that it is done, in one assignment
            done.set()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    grace = GRACE if grace is None else grace
    timed_out, box = _wait_worker(route, done, held, seconds + grace * 3 + (LOAD_SECONDS if spec.get("vectors") else 0), grace)
    if box is None:  # not done, after its time out
        getattr(route, "force_stop", lambda: None)()
        raise Stuck("a route did not end after its time limit; run the same command again to continue")
    if "provider" in box:
        raise box["provider"]
    result = box.get("result")
    counts = {"requests": 0, "request_bytes": 0, "seconds": 0.0, **dict.fromkeys(USAGE, 0),
              **dict.fromkeys(SESSION_COUNTS, 0), "tool_calls": 0, "refused": 0, "tool_bytes": 0,
              "tool_seconds": 0.0, "tool_timeouts": 0, "shortfalls": {},
              **({MEANING[1]: UNKNOWN} if spec.get("vectors") else {})}  # until the gate's own word is there
    if not isinstance(result, SessionResult) or result.outcome not in OUTCOMES:
        reported = box.get("error") if isinstance(box.get("error"), dict) else {}
        counts.update({key: value for key in (*USAGE, *SESSION_COUNTS)
                       if type(value := reported.get(key, 0)) is int and value >= 0})
        counts.update(requests=1, seconds=round(time.monotonic() - started, 3))
        outcome = "timeout" if timed_out or box.get("late") else "route error" if "error" in box or result is None \
            else "bad reply"
        return outcome, None, [], counts, [{"failed": outcome, "cause": box.get("cause", "no result")}]
    counts.update({key: value for key in (*USAGE, *SESSION_COUNTS)
                   if type(value := result.usage.get(key, 0)) is int and value >= 0})
    counts.update({key: value for key, value in result.gate.items() if key in counts or key in MEANING})
    counts.update(requests=result.requests, request_bytes=result.request_bytes,
                  seconds=round(time.monotonic() - started - waited(result.log), 3))  # less the wait for V's model
    if timed_out:
        return "timeout", None, result.exchange, counts, [*result.log, {"failed": "timeout", "cause": "outer deadline"}]
    if result.outcome == "reply" and not isinstance(result.reply, str):
        return "bad reply", None, result.exchange, counts, result.log
    return result.outcome, result.reply if result.outcome == "reply" else None, result.exchange, counts, result.log
