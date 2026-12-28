"""A stand-in for the `claude` command line in the route's tests: no model, no network. It reads its plan from
``fake_claude.plan.json`` beside itself, answers ``auth status`` and ``--version``, and for ``-p`` starts the tool
server of ``--mcp-config`` (the real gate) and drives it over the tool protocol as its plan says, printing the
stream the real command line prints. It records its arguments, environment and folders in
``fake_claude.record.jsonl`` beside itself. The account it reports is invented; the harness must not read its
address."""

import json
import os
import platform
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = json.load(open(os.path.join(HERE, "fake_claude.plan.json"), encoding="utf-8"))
EMAIL = PLAN.get("email", "reader.test@example.invalid")


def record(entry):
    with open(os.path.join(HERE, "fake_claude.record.jsonl"), "a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


EMITTED = {"result": False}
# A signal handler that writes while the main code is inside a write of the same stream fails ("reentrant call":
# CPython runs handlers inside a buffered flush), and what it meant to write is lost. So every write of the stream is
# GUARDED: a signal that arrives during one is deferred and handled as soon as that write has ended, never in it.
GUARD = {"busy": False, "deferred": [], "handler": None}


def guarded(io):
    GUARD["busy"] = True
    try:
        return io()
    finally:
        GUARD["busy"] = False
        while GUARD["deferred"]:
            GUARD["handler"](GUARD["deferred"].pop(0), None)


def write_line(text):
    def io():
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
    guarded(io)


def emit(event):
    EMITTED["result"] = EMITTED["result"] or event.get("type") == "result"
    write_line(json.dumps(event))


def option(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def usage(n):
    return {"input_tokens": 3, "cache_creation_input_tokens": 100 * n, "cache_read_input_tokens": 10 * n,
            "output_tokens": 7}


class Server:
    def __init__(self, config):
        name, spec = next(iter(config["mcpServers"].items()))
        self.name, self.ident = name, 0
        self.proc = subprocess.Popen([spec["command"], *spec.get("args", [])], env={**os.environ, **spec.get("env", {})},
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.ask("initialize", {"protocolVersion": "2025-06-18"})
        self.tools = self.ask("tools/list", {})["result"]["tools"]

    def ask(self, method, params):
        self.ident += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.ident, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        if PLAN.get("kills"):  # as the real command line: signals to the process it started, the last one after half a second
            for sig, wait in ((signal.SIGINT, 0.1), (signal.SIGTERM, 0.4), (signal.SIGKILL, None)):
                self.proc.send_signal(sig)
                try:
                    self.proc.wait(wait)
                    return
                except subprocess.TimeoutExpired:
                    pass
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        self.proc.wait(10)


def fill(value, words):
    if isinstance(value, str):
        for key, word in words.items():
            value = value.replace("{" + key + "}", word)
        return value
    if isinstance(value, dict):
        return {k: fill(v, words) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, words) for v in value]
    return value


def answer_of(server, tools, name, arguments, use):
    if name in tools:  # the command line refuses any other name itself, prefix or not
        answer = server.ask("tools/call", {"name": name.split("__", 2)[2], "arguments": arguments,
                                           "_meta": {"claudecode/toolUseId": use}})
        return (answer.get("result", {}).get("content", [{"type": "text", "text": "error"}]),
                answer.get("result", {}).get("isError", False))
    return [{"type": "text", "text": f"<tool_use_error>No such tool available: {name}"}], True


def session(args, text):
    words = {"email": EMAIL, "cwd": os.getcwd(), "os": f"{platform.system()} {platform.release()}",
             "today": PLAN.get("today", "")}
    system = option(args, "--system-prompt", "")
    seen = system + "\n" + text
    rules = PLAN["judge"] if "--json-schema" in args else PLAN["reader"]
    rule = next((r for r in rules if r.get("if", "") in seen), {"steps": [{"reply": ""}]})
    retry = {"type": "system", "subtype": "api_retry", "attempt": 3, "max_retries": 10,
             "retry_delay_ms": 100, "error_status": 429, "error": "rate_limit",
             "usage_limit": {"resets_at": 1800000000, "rate_limit_type": "five_hour"}}
    rejected = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1800000000}}
    modes = {
        "provider": [{"reply": "", "result": {"is_error": True}}],
        "provider_status": [{"reply": "", "result": {"is_error": True, "api_error_status": 429}}],
        "status_only": [{"reply": "", "result": {"api_error_status": 429}}],
        "terminal": [{"reply": "", "result": {"terminal_reason": "api_error"}}],
        "retry_ok": [{"event": retry}, {"reply": "right"}],
        "retry_timeout": [{"event": retry}, {"sleep": 30}],
        "retry_exit": [{"event": retry}],
        "rejected_ok": [{"event": rejected}, {"reply": "right"}],
        "rejected_exit": [{"event": rejected}],
    }
    steps = fill(modes[rule["mode"]] if "mode" in rule else rule["steps"], words)
    config = json.loads(option(args, "--mcp-config", "null") or "null")
    server = Server(config) if config else None
    tools = ([f"mcp__{server.name}__{t['name']}" for t in server.tools] if server else
             ["StructuredOutput"] if "--json-schema" in args else [])
    init = {"type": "system", "subtype": "init", "tools": tools, "model": option(args, "--model"),
            "mcp_servers": [{"name": server.name, "status": "connected"}] if server else [],
            "apiKeySource": "none", "permissionMode": option(args, "--permission-mode"), "skills": [],
            "slash_commands": [], "plugins": [{"name": "p", "path": "builtin", "source": "p@builtin"}],
            "cwd": os.getcwd(), "original_cwd": os.getcwd(),
            "memory_paths": {"auto": "/nonexistent/fake/memory/"}}
    for event in rule.get("before", []):  # events before the first message
        emit(event)
    time.sleep(rule.get("before_delay", 0))  # the first message comes that much later
    if PLAN.get("cwd_link"):  # the working folder named through a link
        os.symlink(os.getcwd(), PLAN["cwd_link"])
        init["cwd"] = init["original_cwd"] = PLAN["cwd_link"]
    if rule.get("init", {}) is None:  # a session that gives no first message
        init = None
    else:
        init.update(rule.get("init", {}))
        for key in rule.get("drop", []):
            init.pop(key, None)
        emit(init)
        if rule.get("twice"):  # the same first message again
            emit(init)
    stopped = {"by": None}

    def interrupted(signum, frame):
        if GUARD["busy"]:  # inside a write: handled when it ends (see ``guarded``)
            GUARD["deferred"].append(signum)
            return
        stopped["by"] = signum
        for i, late in enumerate(rule.get("interrupt", []) if signum == signal.SIGINT else []):  # after the limit
            if "event" in late:
                emit(late["event"])
            elif "raw" in late:
                write_line(late["raw"])
            elif "call" in late:
                use = f"late{i}"
                emit({"type": "assistant", "message": {"id": f"late{i}", "usage": usage(1), "content": [
                    {"type": "tool_use", "id": use, "name": late["call"], "input": late.get("arguments", {})}]}})
                content, error = answer_of(server, tools, late["call"], late.get("arguments", {}), use)
                emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": use,
                                                               "content": content, "is_error": error}]}})
        if signum == signal.SIGINT and not rule.get("deaf") and EMITTED["result"]:
            sys.exit(0)  # the command line has ended its turn already: an interrupt adds no second result
        if signum == signal.SIGINT and not rule.get("deaf"):
            emit({"type": "result", "subtype": "error_during_execution", "is_error": True,
                  "usage": {"input_tokens": 0, "output_tokens": 0}})
            sys.exit(0)
        if signum == signal.SIGTERM and not rule.get("deaf"):
            sys.exit(143)

    GUARD["handler"] = interrupted
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    turn = 0
    for step in steps:
        turn += 1
        if "raw" in step:  # a line that is not JSON
            write_line(step["raw"])
            continue
        if "event" in step:
            emit(step["event"])
            continue
        if "bytes" in step:  # bytes that are not UTF-8
            def io():
                sys.stdout.flush()
                sys.stdout.buffer.write(bytes.fromhex(step["bytes"]) + b"\n")
                sys.stdout.buffer.flush()
            guarded(io)
            continue
        if "server_only" in step:  # a call the gate sees that the stream never shows
            server.ask("tools/call", {"name": step["server_only"], "arguments": step.get("arguments", {}),
                                      "_meta": {"claudecode/toolUseId": f"unseen{turn}"}})
            continue
        if "calls" in step:  # one request with several calls: one event per block, then the answers
            message = {"id": f"msg{turn}", "usage": usage(turn), "content": []}
            uses = []
            for i, call in enumerate(step["calls"]):
                use = f"use{turn}_{i}"
                uses.append((use, call))
                emit({"type": "assistant", "message": {**message, "content": [
                    {"type": "tool_use", "id": use, "name": call["call"], "input": call.get("arguments", {})}]}})
            def shown(use, content, error):
                emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": use,
                                                               "content": content, "is_error": error}]}})

            answers = []
            for i, (use, call) in enumerate(uses):
                if i:
                    time.sleep(step.get("pause", 0))  # the next call of the request runs a while later
                answers.append((use, *answer_of(server, tools, call["call"], call.get("arguments", {}), use)))
                if not step.get("swap"):  # each answer streamed as it comes
                    shown(*answers[-1])
                if i == step.get("hold_after"):  # the stop's call: nothing more until the route's signal ends it
                    while True:
                        signal.pause()
            if step.get("swap"):  # the answers given to each other's calls
                answers[0], answers[1] = (answers[0][0], *answers[1][1:]), (answers[1][0], *answers[0][1:])
                for answer in answers:
                    shown(*answer)
            continue
        if "sleep" in step:
            end = time.monotonic() + step["sleep"]
            while time.monotonic() < end:
                time.sleep(0.05)
            continue
        message = {"id": f"msg{turn}", "usage": usage(turn), "content": []}
        if "call" in step:
            use = step.get("id", f"use{turn}")
            message["content"] = [{"type": "tool_use", "id": use, "name": step["call"],
                                   "input": step.get("arguments", {})}]
            emit({"type": "assistant", "message": message})
            name = step["call"]
            if step.get("hang"):  # the call never comes back
                time.sleep(step["hang"])
            if name in tools and not step.get("skip_server"):  # any other name the command line refuses itself
                served = step.get("server_name", name.split("__", 2)[2])  # the tool the gate is asked for
                answer = server.ask("tools/call", {"name": served, "arguments": step.get("arguments", {}),
                                                   "_meta": {"claudecode/toolUseId": use}})
                content = answer.get("result", {}).get("content", [{"type": "text", "text": "error"}])
                if step.get("preview"):
                    content = [{"type": "text", "text": "<persisted-output>\nOutput too large. Preview..."}]
                error = answer.get("result", {}).get("isError", False)
            else:
                content, error = [{"type": "text", "text": f"<tool_use_error>No such tool available: {name}"}], True
            emit({"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": use,
                                                           "content": content, "is_error": error}]}})
            continue
        if "reply" in step:
            message["content"] = [{"type": "text", "text": step["reply"]}]
            message.update(step.get("message", {}))
            emit({"type": "assistant", "message": message})
            result = {"type": "result", "subtype": "success", "is_error": False, "result": step["reply"],
                      "stop_reason": "tool_use" if "--json-schema" in args else "end_turn", "num_turns": turn,
                      "usage": usage(turn)}
            if "--json-schema" in args:
                result["structured_output"] = {"mark": step["reply"]}
            result.update(step.get("result", {}))
            emit(result)
    if server:
        server.close()
    return int(PLAN.get("exit", 0))


def main():
    args = sys.argv[1:]
    record({"args": args, "env": dict(os.environ), "cwd": os.getcwd()})
    if args[:2] == ["auth", "status"]:
        found = {"loggedIn": PLAN.get("logged_in", True), "authMethod": PLAN.get("auth", "claude.ai"),
                 "email": EMAIL, "orgId": PLAN.get("org", "org-invented"), "orgName": "Invented",
                 "subscriptionType": PLAN.get("plan", "max")}
        print(json.dumps({k: v for k, v in found.items() if v is not None}))
        return 0
    if args == ["--version"]:
        print("9.9.9 (Fake)")
        return 0
    if PLAN.get("no_read"):  # a child that does not read its input for a while
        time.sleep(PLAN["no_read"])
    if PLAN.get("read_bytes"):  # a child that closes its input after so many bytes of it, then answers as usual
        got = b""
        while len(got) < PLAN["read_bytes"] and (piece := os.read(0, PLAN["read_bytes"] - len(got))):
            got += piece
        os.close(0)
        text = got.decode("utf-8", "replace")
    else:
        text = sys.stdin.read()
    if "-p" in args and not text:
        print("Error: Input must be provided", file=sys.stderr)
        return 1
    return session(args, text)


if __name__ == "__main__":
    sys.exit(main())
