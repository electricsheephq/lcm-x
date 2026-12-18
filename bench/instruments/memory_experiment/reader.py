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
from dataclasses import dataclass, field

from . import clock
from .prompt import ARMS

LIMIT = 20
STEP_SECONDS = 600.0  # the time a route may take for one step
NAMES = ("scripted",)  # the reader routes a run may name; a real route is added here when it exists
HITS, LINE, ANSWER = 20, 400, 8_000  # arm G's search: hits, characters of a hit, characters of an answer
SEARCH = {"name": "search", "description": (
    "Finds the records of a fixed export of this store (each message with the calls it made, each summary, each "
    "saved tool output) that hold every word of the query, in any order, ignoring case; newest first. At most "
    f"{HITS} hits, each cut to {LINE} characters around a word, {ANSWER} characters in all; 'total' counts every "
    "record that matched. Each hit starts with the record's id, time and session."),
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Words to find."},
        "limit": {"type": "integer", "description": f"Hits to return, 1 to {HITS}."}}, "required": ["query"]},
    "annotations": {"readOnlyHint": True}}
READ = {"name": "read", "description": (
    "Returns one record of the export in full by its id ('message 12', 'summary 3' or 'saved <name>'), within "
    "max_tokens (default 4000); page with content_offset."),
    "inputSchema": {"type": "object", "properties": {
        "id": {"type": "string"}, "max_tokens": {"type": "integer", "description": "Token budget (default 4000)."},
        "content_offset": {"type": "integer", "description": "Character offset to start from."}}, "required": ["id"]},
    "annotations": {"readOnlyHint": True}}
USAGE = ("input_tokens", "cached_tokens", "output_tokens", "retries")
OUTCOMES = ("reply", "call limit", "route error", "bad reply", "timeout")
LAST_CALL = "Answer now: at most one more tool call will run, and after it you must answer."
NO_CALL = "Answer now: no tool call is left."


@dataclass
class Step:
    """What a route returns: one tool call (``name`` and ``arguments``) or the final ``reply``."""
    name: str | None = None
    arguments: dict = field(default_factory=dict)
    reply: str | None = None
    usage: dict = field(default_factory=dict)  # USAGE, as the route reports it


class Route:
    """The interface a reader route fills. ``name`` comes from ``NAMES``; there is no default route."""
    name = ""

    def step(self, prompt, tools, exchange):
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


class Gate:
    """The arm's tools on one moment, at T."""

    def __init__(self, arm_name, moment, reader=None, records=None):
        self.arm, self.moment, self.reader = ARMS[arm_name], moment, reader
        self.records = records or []
        self.calls, self.refused, self.bytes, self.seconds = 0, 0, 0, 0.0
        self.log = []  # every request and every tool call, with its size and time (private)

    @property
    def definitions(self):
        from hermes_lcm.mcp_reader import tool_definitions

        return [SEARCH, READ] if self.arm.search else tool_definitions(set(), self.moment.config())

    def names(self):
        return [tool["name"] for tool in self.definitions]

    def call(self, name, arguments):
        """One call; returns (text, refused). A tool the arm does not have is refused here, not only left out."""
        self.calls += 1
        if name not in self.names():
            self.refused += 1
            return json.dumps({"error": f"tool {name} is not available; the tools are: {', '.join(self.names())}"}), \
                True
        started = time.monotonic()
        with clock.at(self.moment.t_time):
            if not self.arm.search:
                text, _ = self.reader.call(name, arguments)
            else:
                text = (search if name == "search" else read)(self.records, arguments)
        self.seconds += time.monotonic() - started
        self.bytes += len(text.encode("utf-8"))
        return text, False


def _hit(record, text, at):
    start = max(0, min(at - LINE // 2, len(text) - LINE))
    return f"{record['id']} · {record['time']} · {record['session']}: {' '.join(text[start:start + LINE].split())}"


def search(records, arguments):
    """Arm G's search: every word of the query in a record, any order, newest first, bounded."""
    query = arguments.get("query") if isinstance(arguments, dict) else None
    words = query.casefold().split() if isinstance(query, str) else []
    if not words:
        return json.dumps({"error": "query must hold a word"})
    limit = arguments.get("limit", HITS)
    limit = min(HITS, max(1, limit)) if type(limit) is int else HITS
    hits, total, size, cut = [], 0, 0, False
    for record in records:  # the export is newest first
        text = record["text"]
        folded = text.casefold()
        if not all(word in folded for word in words):
            continue
        total += 1
        if len(hits) < limit and not cut:
            hit = _hit(record, text, folded.find(words[0]))
            if size + len(hit) > ANSWER:
                cut = True
            else:
                hits.append(hit)
                size += len(hit)
    return json.dumps({"hits": hits, "total": total, "cut": cut or total > len(hits)})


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


def _bounded(route, prompt, tools, exchange, seconds):
    """One step within ``seconds``: (step, outcome) with outcome None when the route answered with a step."""
    box = {}

    def run():
        try:
            box["step"] = route.step(prompt, tools, exchange)
        except Exception:  # noqa: BLE001 - a route failure is this run's outcome
            box["error"] = True

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        return None, "timeout"
    if "error" in box:
        return None, "route error"
    step = box.get("step")
    valid = isinstance(step, Step) and isinstance(step.usage, dict) and (
        isinstance(step.reply, str) or (step.reply is None and isinstance(step.name, str)
                                         and isinstance(step.arguments, dict)))
    return (step, None) if valid else (None, "bad reply")


def ask(route, prompt, gate, *, step_seconds=STEP_SECONDS):
    """One case on one arm: the loop of requests and tool calls. Returns the outcome, the reply, the exchange
    (private) and the counts (public); ``gate.log`` keeps each request and each call (private)."""
    exchange, counts = [], {"requests": 0, "request_bytes": 0, "seconds": 0.0, **dict.fromkeys(USAGE, 0)}
    started = time.monotonic()
    outcome, reply = "route error", None
    tools = gate.definitions
    while True:
        size = len((prompt.system + prompt.user + json.dumps(tools) + json.dumps(exchange)).encode("utf-8"))
        counts["requests"] += 1
        counts["request_bytes"] += size
        asked = time.monotonic()
        step, failed = _bounded(route, prompt, tools, [dict(entry) for entry in exchange], step_seconds)
        entry = {"request_bytes": size, "seconds": round(time.monotonic() - asked, 3)}
        if failed:
            gate.log.append({**entry, "failed": failed})
            outcome = failed
            break
        usage = {key: value for key in USAGE if type(value := step.usage.get(key, 0)) is int and value >= 0}
        for key, value in usage.items():
            counts[key] += value
        gate.log.append({**entry, **usage})
        if step.reply is not None:
            outcome, reply = "reply", step.reply
            break
        if gate.calls >= LIMIT:
            outcome = "call limit"
            break
        called = time.monotonic()
        text, refused = gate.call(step.name, step.arguments)
        gate.log.append({"tool": step.name, "bytes": len(text.encode("utf-8")), "refused": refused,
                         "seconds": round(time.monotonic() - called, 3)})
        done = {"name": step.name, "arguments": step.arguments, "result": text, "refused": refused}
        if gate.calls >= LIMIT - 1:  # the reader learns before its last call that it must answer
            done["notice"] = NO_CALL if gate.calls >= LIMIT else LAST_CALL
        exchange.append(done)
    counts.update(seconds=round(time.monotonic() - started, 3), tool_calls=gate.calls, refused=gate.refused,
                  tool_bytes=gate.bytes, tool_seconds=round(gate.seconds, 3))
    return outcome, reply, exchange, counts
