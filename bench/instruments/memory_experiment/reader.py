"""D6: the reader. A route answers one case in a fresh session; the gate serves the arm's tools at T.

A route fills one stateless method: it gets the prompt, the arm's tool list and the whole exchange so far, and
returns either one tool call or the final reply, with what it reports as usage. The route runs outside the clock
at T; only the gate's tool calls run inside it. The gate refuses at the call any tool the arm does not have and
says which it has; the loop tells the reader before its last call that it must answer, and stops at 20 calls. A
failure of the route (an error, a reply that is not a step, a step over its time limit) is the run's outcome,
never an answer."""

import json
import threading
import time
from hashlib import sha256
from dataclasses import dataclass, field

from . import clock
from .prompt import ARMS

LIMIT = 20
STEP_SECONDS, GRACE = 600.0, 10.0  # the time a route may take for one step; the time it gets to end after cancel()
CAP = 8_000  # tokens of one tool answer, in every arm; a longer answer is cut and says how to get the rest
NAMES = ("scripted",)  # the reader routes a run may name; a real route is added here when it exists
HITS, LINE = 200, 400  # arm G's search: the most hits of one call (lcm_grep's cap; default 10), characters of a hit
TIME = {"type": ["number", "string"], "description": "Unix seconds or ISO 8601 with a zone; only records of this "
                                                     "time or {} it."}
SEARCH = {"name": "search", "description": (
    "Finds the records of a fixed export of this store (each message with its calls, each summary with its "
    "sources, each saved tool output) that hold every word of the query, in any order, ignoring case; newest "
    f"first. limit (default 10, at most {HITS}) and offset page through them; time_from and time_to bound their "
    "time (a summary's: the span it covers, which must overlap). Each hit starts with the record's id, time and "
    f"session and shows up to {LINE} characters around a word; 'total' counts every record that matched."),
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Words to find."},
        "limit": {"type": "integer", "description": f"Hits to return, 1 to {HITS} (default 10)."},
        "offset": {"type": "integer", "description": "Matches to skip, newest first."},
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
OUTCOMES = ("reply", "call limit", "room used up", "route error", "bad reply", "timeout")
LAST_CALL = "Answer now: at most one more tool call will run, and after it you must answer."
NO_CALL = "Answer now: no tool call is left."
CUT = ("\n[cut at {cap} tokens: the answer goes on; ask again with a smaller limit, an offset, a narrower query or a "
       "content_offset for the rest]")
ROOM_UP = "The room for tool answers is used up: answer now."


class Stuck(RuntimeError):
    """A route did not end within its grace time after cancel(): the run stops, and the same command continues."""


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

        self.arm, self.moment, self.reader = ARMS[arm_name], moment, reader
        self.records = records or []
        self.cap, self.budget = cap, ANSWERS if budget is None else budget
        self.calls, self.refused, self.bytes, self.seconds, self.used = 0, 0, 0, 0.0, 0
        self.full = self.spilled = False  # the room for tool answers is used up; a call itself did not fit
        self.log = []  # every request and every tool call, with its size and time (private)

    @property
    def definitions(self):
        from hermes_lcm.mcp_reader import tool_definitions

        return [SEARCH, READ] if self.arm.search else tool_definitions(set(), self.moment.config())

    def names(self):
        return [tool["name"] for tool in self.definitions]

    def call(self, name, arguments):
        """One call; returns (text, refused). A tool the arm does not have is refused here, not only left out. The
        call itself (its name, its arguments, a notice) is charged to the room for tool answers too; a call that
        does not fit runs no tool, and the case ends."""
        from .prompt import count

        self.calls += 1
        frame = count(json.dumps({"name": name, "arguments": arguments, "result": "", "refused": False,
                                  "notice": LAST_CALL}))
        self.used += frame
        if self.used + count(json.dumps(ROOM_UP)) > self.budget:
            self.full = self.spilled = True
            return ROOM_UP, False
        refused = name not in self.names()
        if refused:
            self.refused += 1
            text = json.dumps({"error": f"tool {name} is not available; the tools are: {', '.join(self.names())}"})
        else:
            started = time.monotonic()
            with clock.at(self.moment.t_time):
                if not self.arm.search:
                    text, _ = self.reader.call(name, arguments)
                else:
                    text = (search if name == "search" else read)(self.records, arguments)
            self.seconds += time.monotonic() - started
        return self.hold(text), refused

    def hold(self, text):
        """One answer under the cap, and all answers of the case under the room set aside for them."""
        from hermes_lcm.tools import _truncate_text_to_token_budget

        from .prompt import count

        if count(text) > self.cap:
            note = CUT.format(cap=self.cap)
            text = _truncate_text_to_token_budget(text, self.cap - count(note))[0] + note
        if self.used + count(json.dumps(text)) > self.budget - count(json.dumps(ROOM_UP)):
            self.full, text = True, ROOM_UP
        self.used += count(json.dumps(text))
        self.bytes += len(text.encode("utf-8"))
        return text


def _hit(record, text, at):
    start = max(0, min(at - LINE // 2, len(text) - LINE))
    return f"{record['id']} · {record['time']} · {record['session']}: {' '.join(text[start:start + LINE].split())}"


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
    """Arm G's search: every word of the query in a record, any order, newest first, with a limit, an offset and
    a time window, as lcm_grep has them."""
    query = arguments.get("query") if isinstance(arguments, dict) else None
    words = query.casefold().split() if isinstance(query, str) else []
    if not words:
        return json.dumps({"error": "query must hold a word"})

    def number(key, default, low, high):
        value = arguments.get(key, default)
        return min(high, max(low, value)) if type(value) is int else default

    limit, offset = number("limit", 10, 1, HITS), number("offset", 0, 0, 10 ** 9)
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
        if offset < total <= offset + limit:
            hits.append(_hit(record, text, folded.find(words[0])))
    return json.dumps({"hits": hits, "total": total, "offset": offset, "has_more": total > offset + len(hits)})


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
                       **tools._slice_content_for_response(record["text"], max_tokens, offset)})


def _bounded(route, prompt, tools, exchange, seconds, grace):
    """One step within ``seconds``: (step, outcome, usage). On time out the route is cancelled and the step must end
    within ``grace``, before anything else runs at T; else ``Stuck``."""
    box = {}

    def run():
        try:
            box["step"] = route.step(prompt, tools, exchange)
        except Exception as error:  # noqa: BLE001 - a route failure is this run's outcome
            box["error"] = getattr(error, "usage", None)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        route.cancel()
        worker.join(grace)
        if worker.is_alive():
            raise Stuck("a route did not end after its time limit; run the same command again to continue")
        late = box.get("step").usage if isinstance(box.get("step"), Step) else box.get("error")
        return None, "timeout", late if isinstance(late, dict) else {}
    if "error" in box:
        return None, "route error", box["error"] if isinstance(box["error"], dict) else {}
    step = box.get("step")
    usage = step.usage if isinstance(step, Step) and isinstance(step.usage, dict) else {}
    valid = isinstance(step, Step) and isinstance(step.usage, dict) and (
        isinstance(step.reply, str) or (step.reply is None and isinstance(step.name, str)
                                         and isinstance(step.arguments, dict)))
    return (step, None, usage) if valid else (None, "bad reply", usage)


def ask(route, prompt, gate, *, step_seconds=STEP_SECONDS, grace=None):
    """One case on one arm: the loop of requests and tool calls. Returns the outcome, the reply, the exchange
    (private) and the counts (public); ``gate.log`` keeps each request and each call (private). Every request is
    counted, a failed one too, with the tokens the route reports for it."""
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
            outcome, reply = "reply", step.reply
            break
        if gate.calls >= LIMIT:
            outcome = "call limit"
            break
        if gate.full:  # it was told that the room for tool answers is used up, and called again
            outcome = "room used up"
            break
        called = time.monotonic()
        text, refused = gate.call(step.name, step.arguments)
        gate.log.append({"tool": step.name, "bytes": len(text.encode("utf-8")), "refused": refused,
                         "seconds": round(time.monotonic() - called, 3)})
        done = {"name": step.name, "arguments": step.arguments, "result": text, "refused": refused}
        if gate.spilled:  # the call alone passed the room: no request may carry it
            exchange.append(done)
            outcome = "room used up"
            break
        if gate.calls >= LIMIT - 1:  # the reader learns before its last call that it must answer
            done["notice"] = NO_CALL if gate.calls >= LIMIT else LAST_CALL
        exchange.append(done)
    counts.update(seconds=round(time.monotonic() - started, 3), tool_calls=gate.calls, refused=gate.refused,
                  tool_bytes=gate.bytes, tool_seconds=round(gate.seconds, 3))
    return outcome, reply, exchange, counts
