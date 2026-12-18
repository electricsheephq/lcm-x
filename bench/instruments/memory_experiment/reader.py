"""D6: the reader. A route answers one case in a fresh session; the gate serves the arm's tools at T.

A route fills one stateless method: it gets the prompt, the arm's tool list and the whole exchange so far, and
returns either one tool call or the final reply, with what it reports as usage. The gate refuses at the call any
tool the arm does not have, stops at 20 calls, sets every clock to T and counts sizes and times."""

import json
import time
from dataclasses import dataclass, field

from . import clock
from .prompt import ARMS

LIMIT = 20
HITS, LINE, ANSWER = 20, 400, 8_000  # arm G's bounds: hits, characters of a hit, characters of an answer
SEARCH = {"name": "search", "description": (
    "Finds the lines of a fixed text export of this store (one message, summary or saved tool output per line, "
    f"messages with their time) that contain the query, ignoring case. At most {HITS} hits, each cut to {LINE} "
    f"characters, and {ANSWER} characters in all; 'total' counts every line that matched."),
    "inputSchema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "Text to find, as typed."},
        "limit": {"type": "integer", "description": f"Hits to return, 1 to {HITS}."}}, "required": ["query"]},
    "annotations": {"readOnlyHint": True}}
USAGE = ("input_tokens", "cached_tokens", "output_tokens", "retries")
OUTCOMES = ("reply", "call limit", "route error")


@dataclass
class Step:
    """What a route returns: one tool call (``name`` and ``arguments``) or the final ``reply``."""
    name: str | None = None
    arguments: dict = field(default_factory=dict)
    reply: str | None = None
    usage: dict = field(default_factory=dict)  # USAGE, as the route reports it


class Route:
    """The interface a reader route fills. ``name`` is recorded publicly; there is no default route."""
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

    def __init__(self, arm_name, moment, reader=None, export_lines=None):
        self.arm, self.moment, self.reader, self.lines = ARMS[arm_name], moment, reader, export_lines
        self.calls, self.refused, self.bytes, self.seconds = 0, 0, 0, 0.0
        self.log = []  # every request and every tool call, with its size and time (private)

    @property
    def definitions(self):
        from hermes_lcm.mcp_reader import tool_definitions

        return [SEARCH] if self.arm.search else tool_definitions(set(), self.moment.config())

    def names(self):
        return {tool["name"] for tool in self.definitions}

    def call(self, name, arguments):
        """One call; returns (text, refused). A tool the arm does not have is refused here, not only left out."""
        self.calls += 1
        if name not in self.names():
            self.refused += 1
            return json.dumps({"error": f"tool {name} is not available"}), True
        started = time.monotonic()
        with clock.at(self.moment.t_time):
            if self.arm.search:
                text = search(self.lines, arguments)
            else:
                text, _ = self.reader.call(name, arguments)
        self.seconds += time.monotonic() - started
        self.bytes += len(text.encode("utf-8"))
        return text, False


def search(lines, arguments):
    """Arm G's one tool: lines that hold the query, bounded in hits and in size."""
    query = arguments.get("query") if isinstance(arguments, dict) else None
    if not isinstance(query, str) or not query.strip():
        return json.dumps({"error": "query must be a non-empty string"})
    limit = arguments.get("limit", HITS)
    limit = min(HITS, max(1, limit)) if type(limit) is int else HITS
    needle, hits, total, size, cut = query.casefold(), [], 0, 0, False
    for text in lines:
        at = text.casefold().find(needle)
        if at < 0:
            continue
        total += 1
        if len(hits) < limit and not cut:
            start = max(0, min(at - LINE // 2, len(text) - LINE))
            hit = text[start:start + LINE]
            if size + len(hit) > ANSWER:
                cut = True
            else:
                hits.append(hit)
                size += len(hit)
    return json.dumps({"hits": hits, "total": total, "cut": cut or total > len(hits)})


def ask(route, prompt, gate):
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
        try:
            step = route.step(prompt, tools, list(exchange))
        except Exception:  # noqa: BLE001 - a route failure is this run's outcome
            gate.log.append({"request_bytes": size, "seconds": round(time.monotonic() - asked, 3), "failed": True})
            break
        usage = {key: value for key in USAGE if type(value := step.usage.get(key, 0)) is int and value >= 0}
        for key, value in usage.items():
            counts[key] += value
        gate.log.append({"request_bytes": size, "seconds": round(time.monotonic() - asked, 3), **usage})
        if step.reply is not None:
            outcome, reply = "reply", step.reply
            break
        if gate.calls >= LIMIT:
            outcome = "call limit"
            break
        called = time.monotonic()
        text, refused = gate.call(step.name, step.arguments)
        gate.log.append({"tool": str(step.name), "bytes": len(text.encode("utf-8")), "refused": refused,
                         "seconds": round(time.monotonic() - called, 3)})
        exchange.append({"name": step.name, "arguments": step.arguments, "result": text, "refused": refused})
    counts.update(seconds=round(time.monotonic() - started, 3), tool_calls=gate.calls, refused=gate.refused,
                  tool_bytes=gate.bytes, tool_seconds=round(gate.seconds, 3))
    return outcome, reply, exchange, counts
