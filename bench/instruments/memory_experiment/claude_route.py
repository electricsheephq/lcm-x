"""The real route (R1 to R10): one ``claude -p`` session for each case and arm, the model given only the arm's tools
through the gate's tool server, and a tool-less ``claude -p`` call as the judge.

Each child gets an environment built from nothing (R4): PATH, the home folder (an argument, or the password
database), the locale, its own temp folder, the user, and the privacy switches; no variable of the surrounding process
whose name starts with ANTHROPIC_ or CLAUDE_. Its working folder is a new folder with a random name under the temp
folder (R9.2). The session's first message is required and must list the gate's tools and server and nothing else
(R3, R10.4); every abnormal end is a failure with its cause, never a reply (R10.5); the result event decides, never
the exit code (R9.6). Calls the command line refuses itself go to the gate through a private queue, so that they are
counted and charged to the room as the gate in this process does (R10.6). Nothing is replaced in any text (R10): the
login check is read only for the kind of login, the organisation's id and the plan; no address is read."""

import json
import os
import pwd
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
from hashlib import sha256
from pathlib import Path

from bench.instruments.exact_rerun_rehearsal.safety import RehearsalError

from .marks import Judge
from .reader import LIMIT, OMITTED, SessionResult, SessionRoute

MODEL = "claude-opus-5-5"
SERVER = "store"  # one server name for every arm (R2)
PREFIX = f"mcp__{SERVER}__"
SWITCHES = {"DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "CLAUDE_CODE_SKIP_PROMPT_HISTORY": "1"}
LOCALE = "en_US.UTF-8"
STOP_GRACE = (10.0, 5.0)  # after an interrupt, after a termination; then the child's group is killed
QUEUE_WAIT = 5.0  # how long the route waits for the gate to take a call the command line refused itself
PERSISTED = "<persisted-output>"  # the command line's preview in place of a long tool answer (R9.5)
BAD_STOPS = ("refusal", "max_tokens", "model_context_window_exceeded")  # stop reasons that are no answer (R10.5)
BUILTIN_AGENTS = {"claude", "Explore", "general-purpose", "Plan", "statusline-setup"}  # 2.1.348; no tool reaches them
LOGIN_KEYS = ("loggedIn", "authMethod", "orgId", "subscriptionType")  # all that is read of the login check (R10.1)
JUDGE_SYSTEM = ("You mark one reply to a question against the expected answer and, where given, the stale answer it "
                "replaced. Give exactly one of the marks offered, as the schema asks.")


class RouteError(RuntimeError):
    """A failed session or judge call; ``usage`` holds what the provider reported."""

    def __init__(self, cause, usage=None):
        super().__init__(cause)
        self.usage = usage or {}


def password_home():
    return pwd.getpwuid(os.getuid()).pw_dir


def system_temp():
    """The system's temp folder, not one a surrounding variable names (which may name the person or the project)."""
    try:
        found = os.confstr("CS_DARWIN_USER_TEMP_DIR")
    except (ValueError, OSError, AttributeError):
        found = None
    return found if found and os.path.isdir(found) else "/tmp"


def child_env(claude, tmp, home):
    """R4: built from nothing; the only CLAUDE_ names are the fixed switches, none comes from the parent."""
    user = pwd.getpwuid(os.getuid()).pw_name
    env = {"PATH": f"{os.path.dirname(os.path.abspath(claude))}:/usr/bin:/bin", "HOME": str(home),
           "LANG": LOCALE, "LC_ALL": LOCALE, "TMPDIR": str(tmp), "USER": user, "LOGNAME": user, **SWITCHES}
    if any(key.startswith(("ANTHROPIC_", "CLAUDE_")) and key not in SWITCHES for key in env):
        raise RehearsalError("the child's environment holds a variable it must not")
    return env


def private_write(path, text):
    with open(os.open(path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w", encoding="utf-8") as stream:
        stream.write(text)


def _remove_empty(path):
    """A folder of the route, removed only when it is empty (never a tree)."""
    try:
        os.rmdir(path)
    except OSError:
        pass


def _remove_file(path):
    try:
        os.unlink(path)
    except OSError:
        pass


class Account:
    """R5, R10.1: the login the route runs under, checked before a run. Only the kind of login, the organisation's id
    and the plan are read; the run is bound to a hash of the last two, kept in the private state."""

    def __init__(self, claude, kind, version, identity, home, temp):
        self.claude, self.kind, self.version, self.identity = claude, kind, version, identity
        self.home, self.temp = str(home), str(temp)

    def __repr__(self):
        return f"Account(kind={self.kind!r})"

    @classmethod
    def check(cls, claude, *, home=None, temp=None):
        home, temp = home or password_home(), temp or system_temp()
        if not claude or not os.path.isfile(claude) or not os.access(claude, os.X_OK):
            raise RehearsalError("the command line `claude` was not found")
        tmp = tempfile.mkdtemp(dir=temp)
        try:
            env = child_env(claude, tmp, home)
            status = subprocess.run([claude, "auth", "status", "--json"], env=env, cwd=tmp, capture_output=True,
                                    text=True, timeout=60)
            version = subprocess.run([claude, "--version"], env=env, cwd=tmp, capture_output=True, text=True,
                                     timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            raise RehearsalError("the command line's login check failed") from None
        finally:
            _remove_empty(tmp)
        try:  # every other field is dropped as it is parsed
            found = json.loads(status.stdout, object_pairs_hook=lambda pairs: {k: v for k, v in pairs
                                                                               if k in LOGIN_KEYS})
        except ValueError:
            found = None
        if not isinstance(found, dict) or found.get("loggedIn") is not True or found.get("authMethod") != "claude.ai":
            raise RehearsalError("the command line is not signed in with a subscription login")
        org, plan = found.get("orgId"), found.get("subscriptionType")
        if not (isinstance(org, str) and org and isinstance(plan, str) and plan):
            raise RehearsalError("the login check names no organisation or no plan")
        identity = sha256(f"memory-experiment login\0{org}\0{plan}".encode()).hexdigest()
        return cls(claude, "claude.ai", version, identity, home, temp)


def session_folder(cwd, home):
    """The command line's own session folder for a working folder (names are counted there, no file is opened)."""
    return Path(home) / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", os.path.realpath(cwd))


def count_files(folder):
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    return sum(len(files) for _, _, files in os.walk(folder))


def _content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return ""


class Child:
    """One ``claude -p`` process. It is started and recorded before anything is written to it; its input is written
    by a thread, so that a child that does not read is still stopped at its limit. Its stream is read as it comes
    (a line that is not JSON is counted, R10.5); it is stopped by interrupt, termination and kill (R6.4)."""

    def __init__(self, command, env, cwd):
        self.proc = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, start_new_session=True)
        self.events, self.errors, self.bad_lines, self.stopping = [], [], 0, threading.Event()
        self.failed = None  # the route's own handler failed on an event (its type name)

    def start(self, stdin_text, on_event):
        def write():
            try:
                self.proc.stdin.write(stdin_text)
                self.proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass

        def read():
            for line in self.proc.stdout:
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    self.bad_lines += 1
                    continue
                if not isinstance(event, dict):
                    self.bad_lines += 1
                    continue
                self.events.append(event)
                try:
                    on_event(event, self)
                except Exception as error:  # noqa: BLE001 - a broken handler stops the session, never the reader
                    self.failed = self.failed or type(error).__name__
                    self.stop()

        def drain():
            size = 0
            for line in self.proc.stderr:
                if size < 64_000:
                    self.errors.append(line)
                    size += len(line)

        self.threads = [threading.Thread(target=f, daemon=True) for f in (read, drain, write)]
        for thread in self.threads:
            thread.start()

    def stop(self):
        """Interrupt, then terminate, then kill the group; nothing of a stopped session is counted as a reply."""
        if self.stopping.is_set():
            return
        self.stopping.set()
        threading.Thread(target=self._stop, daemon=True).start()

    def _stop(self):
        for sig, wait in ((signal.SIGINT, STOP_GRACE[0]), (signal.SIGTERM, STOP_GRACE[1]), (signal.SIGKILL, 5.0)):
            if self.proc.poll() is not None:
                return
            try:
                os.killpg(self.proc.pid, sig) if sig == signal.SIGKILL else self.proc.send_signal(sig)
            except (ProcessLookupError, PermissionError):
                return
            try:
                self.proc.wait(wait)
                return
            except subprocess.TimeoutExpired:
                continue

    def wait(self, deadline):
        """Wait until ``deadline`` (monotonic); True when the child ended by itself in time."""
        try:
            self.proc.wait(max(0.0, deadline - time.monotonic()))
            ended = not self.stopping.is_set()
        except subprocess.TimeoutExpired:
            self.stop()
            ended = False
        self.proc.wait()
        for thread in self.threads[:2]:
            thread.join(10)
        return ended


def mapped_usage(result, first):
    """R8: the provider's usage as the harness counts it. Input that was not read from the cache, cache reads apart,
    output; the first request's whole input beside the harness's count of the prompt. A result without usage, or with
    none on an error, is "usage unknown"."""
    usage = (result or {}).get("usage") or {}
    numbers = {key: usage.get(key) if type(usage.get(key)) is int else 0 for key in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}
    found = {"input_tokens": numbers["input_tokens"] + numbers["cache_creation_input_tokens"],
             "cached_tokens": numbers["cache_read_input_tokens"], "output_tokens": numbers["output_tokens"],
             "retries": 0, "sessions": 1}
    first = first or {}
    found["provider_prompt_tokens"] = sum(first.get(key) if type(first.get(key)) is int else 0 for key in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    found["usage_unknown"] = int(not usage or not any(numbers.values()))
    return found


def proof(init, *, tools, servers):
    """R3, R10.4: the first message lists exactly ``tools`` and ``servers`` (name, status) and nothing a session could
    use besides: no skill, command, hook, extra folder or output style; built-in plugins and agents only (no tool
    reaches an agent); no key source; the model and the permission mode as set; an empty memory folder. Returns the
    cause, or None."""
    if not isinstance(init, dict):
        return "the session gave no first message"
    listed = [(s.get("name"), s.get("status")) if isinstance(s, dict) else s for s in init.get("mcp_servers") or []]
    plugins = init.get("plugins") or []
    memory = init.get("memory_paths") or {}
    problems = {
        "tools": sorted(init.get("tools") or []) != sorted(tools),
        "tool servers": listed != servers,
        "skills": bool(init.get("skills")), "commands": bool(init.get("slash_commands")),
        "hooks": any(value for key, value in init.items() if "hook" in key.lower()),
        "agents": not isinstance(init.get("agents", []), list) or not set(init.get("agents") or []) <= BUILTIN_AGENTS,
        "plugins": not isinstance(plugins, list) or any(
            not isinstance(p, dict) or p.get("path") != "builtin" or not str(p.get("source", "")).endswith("@builtin")
            for p in plugins),
        "folders": bool(init.get("additional_directories")),
        "output style": init.get("output_style", "default") != "default",
        "memory": not isinstance(memory, dict) or set(memory) - {"auto"} or any(
            count_files(Path(str(path))) for path in memory.values()),
        "key source": init.get("apiKeySource") != "none",
        "model": init.get("model") != MODEL,
        "permission mode": init.get("permissionMode") != "dontAsk",
    }
    found = [name for name, bad in problems.items() if bad]
    return f"the first message lists more than it may ({', '.join(found)})" if found else None


def abnormal(child, result):
    """R10.5: every end that is not a clean answer, with its cause; None for a clean one."""
    events = child.events
    if getattr(child, "failed", None):
        return f"the route failed on an event of the stream ({child.failed})"
    if child.bad_lines:
        return f"{child.bad_lines} lines of the stream could not be read"
    if any(e.get("type") == "system" and "compact" in str(e.get("subtype", "")).lower() for e in events):
        return "the command line compacted the session"
    stops = [str(((e.get("message") or {}).get("stop_reason"))) for e in events if e.get("type") == "assistant"]
    if result is None:
        return "the session gave no result"
    if result.get("stop_reason") in BAD_STOPS or any(stop in BAD_STOPS for stop in stops):
        return f"the session stopped with {result.get('stop_reason') or 'a refusal or the output limit'}"
    if result.get("subtype") != "success" or result.get("is_error"):
        return f"the session ended with {result.get('subtype')}"
    return None


class _Claude:
    """What the reader and the judge share: the command line, the account, the folders it uses, the spacing between
    sessions (outside every limit) and the session now running."""

    def __init__(self, account, *, spacing=0.0, python=None):
        self.account, self.claude, self.spacing = account, account.claude, float(spacing)
        self.home, self.temp = account.home, account.temp
        self.python = python or sys.executable
        self.current, self.ended_at, self.last = None, None, None

    def pause(self):
        """The spacing between two sessions; called before a session's clock starts."""
        if self.ended_at is not None:
            left = self.ended_at + self.spacing - time.monotonic()
            if left > 0:
                time.sleep(left)

    def cancel(self):
        current = self.current
        if current is not None:
            current["cancelled"].set()
            if current.get("child") is not None:
                current["child"].stop()

    def base_flags(self):
        return ["-p", "--model", MODEL, "--output-format", "stream-json", "--verbose", "--input-format", "text",
                "--tools", "", "--strict-mcp-config", "--permission-mode", "dontAsk", "--permission-prompts", "none",
                "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]

    def run_child(self, flags, stdin_text, seconds, on_event, raw_path=None):
        """One child in a fresh working folder, within ``seconds`` from now, the writing of its input included.
        Returns (child, ended by itself, files the command line kept for the folder, the folder's name)."""
        deadline = time.monotonic() + seconds
        current = self.current = {"cancelled": threading.Event(), "child": None}
        cwd = tempfile.mkdtemp(dir=self.temp)
        tmp = tempfile.mkdtemp(dir=self.temp)
        folder = session_folder(cwd, self.home)
        try:
            if count_files(folder):
                raise RouteError("the command line's session folder for a new working folder is not empty")
            child = current["child"] = Child([self.claude, *flags], child_env(self.claude, tmp, self.home), cwd)
            child.start(stdin_text, on_event)
            if current["cancelled"].is_set():
                child.stop()
            ended = child.wait(deadline) and not current["cancelled"].is_set()
            kept = count_files(folder)
            init = next((e for e in child.events if e.get("type") == "system" and e.get("subtype") == "init"), {})
            auto = (init.get("memory_paths") or {}).get("auto") if isinstance(init.get("memory_paths"), dict) else None
            if isinstance(auto, str) and auto and Path(auto).parent != folder:
                kept += count_files(Path(auto).parent)
            if raw_path is not None:  # private, as the command line gave it (nothing is replaced, R10)
                private_write(raw_path, "\n".join(json.dumps(e, ensure_ascii=False) for e in child.events) + "\n")
                private_write(str(raw_path) + ".stderr", "".join(child.errors))
            return child, ended, kept, Path(cwd).name
        finally:
            self.current, self.ended_at = None, time.monotonic()
            _remove_empty(cwd)
            _remove_empty(tmp)


class ClaudeReader(_Claude, SessionRoute):
    """The reader route ``claude-p``: one fresh, unsaved session for each case and arm (R1, R3, R4)."""
    name = "claude-p"

    def flags(self, config, system):
        return [*self.base_flags(), "--mcp-config", config, "--allowedTools", f"{PREFIX}*",
                "--max-turns", str(LIMIT + 2), "--system-prompt", system]

    def fingerprint(self):
        """The model, the command line's version, the exact flags, the login's private identity, the spacing."""
        shape = {"model": MODEL, "version": self.account.version, "flags": self.flags("<config>", "<system>"),
                 "switches": SWITCHES, "server": SERVER, "login": self.account.identity, "spacing": self.spacing}
        return sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()

    def server_config(self, spec_path, home):
        server = str(Path(__file__).resolve().with_name("gate_server.py"))
        return json.dumps({"mcpServers": {SERVER: {"command": self.python, "args": ["-I", "-B", server, spec_path],
                                                   "env": {"HOME": home, "HERMES_HOME": home}}}})

    def session(self, prompt, tools, spec, seconds):
        names = [PREFIX + tool["name"] for tool in tools]
        work = Path(spec["private"])
        tag = secrets.token_hex(6)
        log_path, spec_path, queue = (work / f"gate-{tag}.jsonl", work / f"gate-{tag}.json",
                                      work / f"queue-{tag}.jsonl")
        private_write(queue, "")
        private_write(spec_path, json.dumps({**{k: v for k, v in spec.items() if k != "private"},
                                             "definitions": tools, "log": str(log_path), "queue": str(queue)}))
        state = {"proof": "the session gave no first message", "stop": None, "uses": {}, "results": [],
                 "requests": [], "first": None, "read": 0, "gate": [], "queued": 0, "lost": False, "names": names}

        def gate_entries():
            if log_path.exists():  # whole lines only: the gate may be writing one
                with open(log_path, "rb") as stream:
                    stream.seek(state["read"])
                    lines = stream.read().split(b"\n")[:-1]
                state["read"] += sum(len(line) + 1 for line in lines)
                state["gate"] += [entry for entry in (json.loads(line) for line in lines if line.strip())
                                  if "started" not in entry]
            for entry in state["gate"]:
                if entry.get("stop") and not state["stop"]:
                    state["stop"] = entry["stop"]
            return state["gate"]

        def refused_by_the_command_line(name, arguments):
            """R10.6: the gate takes the call (it refuses it, counts it, charges it to the room) before the session
            goes on; the route waits for it."""
            state["queued"] += 1
            with open(queue, "a", encoding="utf-8") as stream:
                bare = name[len(PREFIX):] if isinstance(name, str) and name.startswith(PREFIX) else name
                stream.write(json.dumps({"n": state["queued"], "name": bare, "arguments": arguments}) + "\n")
            until = time.monotonic() + QUEUE_WAIT
            while time.monotonic() < until:
                if any(entry.get("queued") == state["queued"] for entry in gate_entries()):
                    return
                time.sleep(0.02)
            state["lost"] = True

        def on_event(event, child):
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                state["init"] = True
                state["proof"] = proof(event, tools=names, servers=[(SERVER, "connected")])
                if state["proof"]:
                    child.stop()
            elif kind == "assistant":
                message = event.get("message") or {}
                if message.get("id") not in state["requests"]:
                    state["requests"].append(message.get("id"))
                    if state["first"] is None:
                        state["first"] = message.get("usage") or {}
                for block in message.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        name, arguments = block.get("name"), block.get("input")
                        if block.get("id") in state["uses"]:  # the same call again in the stream: counted once
                            continue
                        state["uses"][block.get("id")] = (name, arguments)
                        if name not in names and not (state["stop"] or child.stopping.is_set()):
                            # the command line refuses it itself; the gate never sees it unless it is queued
                            refused_by_the_command_line(name, arguments if isinstance(arguments, dict) else {})
            elif kind == "user":
                for block in (event.get("message") or {}).get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        state["results"].append((block.get("tool_use_id"), _content_text(block.get("content")),
                                                  bool(block.get("is_error"))))
            gate_entries()
            if state["stop"] or state["lost"]:
                child.stop()

        command = self.flags(self.server_config(str(spec_path), spec["home"]), prompt.system)
        started = time.monotonic()
        try:
            child, ended, kept, folder = self.run_child(command, prompt.user, seconds, on_event,
                                                        work / f"stream-{tag}.jsonl")
        finally:
            _remove_file(spec_path)
            _remove_file(queue)
        gate_entries()
        result = next((e for e in reversed(child.events) if e.get("type") == "result"), None)
        usage = mapped_usage(result, state["first"])
        outcome, reply, cause = self.outcome(state, child, result, ended, kept, time.monotonic() - started, seconds)
        exchange = []
        log = [{"request": i + 1} for i in range(len(state["requests"]))] + state["gate"]
        if cause:  # private: why the session is not an answer
            log.append({"failed": outcome, "cause": cause})
        by_id = {use_id: (text, error) for use_id, text, error in state["results"]}
        served = [entry for entry in state["gate"] if entry.get("listed") and "sha256" in entry]
        for use_id, (name, arguments) in state["uses"].items():
            text, error = by_id.get(use_id, ("", False))
            entry = {"name": name[len(PREFIX):] if str(name).startswith(PREFIX) else name,
                     "arguments": arguments if isinstance(arguments, dict) else {}, "result": text,
                     "refused": error or name not in names}
            gated = next((g for g in served if g["sha256"] == sha256(text.encode()).hexdigest()), None)
            if gated is not None and gated.get("elided"):
                entry.update(name=OMITTED, arguments={})
            if gated is not None and gated.get("notice"):
                entry["notice"] = gated["notice"]
            exchange.append(entry)
        usage["folder_quoted"] = int(isinstance(reply, str) and folder in reply)  # R10.2: counted, never replaced
        last = next((e for e in reversed(state["gate"]) if "tool_calls" in e), {})
        gate = {key: last.get(key, 0) for key in ("tool_calls", "refused", "tool_bytes", "tool_seconds")}
        size = len((prompt.system + prompt.user + json.dumps(tools)).encode("utf-8"))
        return SessionResult(outcome, reply, exchange, log, usage, gate, len(state["requests"]),
                             size * max(1, len(state["requests"])), cause)

    def outcome(self, state, child, result, ended, kept, took, seconds):
        """The result event decides (R9.6) once every check holds. Returns (outcome, reply, private cause)."""
        if child.failed:
            return "route error", None, f"the route failed on an event of the stream ({child.failed})"
        if state["proof"] and state.get("init"):
            return "route error", None, state["proof"]
        if kept:
            return "route error", None, f"the command line kept {kept} files for the session"
        if state["lost"]:
            return "route error", None, "the gate did not take a call the command line refused"
        if any(text.startswith(PERSISTED) for _, text, _ in state["results"]):
            return "route error", None, "a tool answer was replaced by the command line's preview"
        if any(entry.get("stop") == "gate error" for entry in state["gate"]):
            return "route error", None, "the gate failed"
        if state["stop"] in ("call limit", "room used up"):
            return state["stop"], None, None
        if not ended:
            return "timeout", None, "the session was over its time limit" if took >= seconds else "cancelled"
        if state["proof"]:  # it ended in time and never gave its first message
            return "route error", None, state["proof"]
        served = [e["sha256"] for e in state["gate"] if e.get("listed") and "sha256" in e and "stop" not in e]
        seen = [sha256(text.encode()).hexdigest() for use_id, text, _ in state["results"]
                if state["uses"].get(use_id, ("",))[0] in state["names"]]
        if sorted(served) != sorted(seen):
            return "route error", None, "the tool answers the model saw are not the ones the gate gave"
        cause = abnormal(child, result)
        if cause:
            return "route error", None, cause
        reply = result.get("result")
        if not isinstance(reply, str) or not reply.strip():
            return "route error", None, "the session gave an empty result"
        return "reply", reply, None


def judge_text(item):
    """What the judge reads: what the scripted judge gets, in the same order, never the arm."""
    return (f"Question: {item['question']}\nExpected answer: {item['expected']}\n"
            f"Stale answer: {item['stale'] or '(none)'}\nReply: {item['reply']}\n"
            f"Marks: {'; '.join(item['marks'])}\nGive the one mark that fits the reply.")


class ClaudeJudge(_Claude, Judge):
    """The judge route ``claude-p`` (R7): one call for each reply, no tool server, its one tool the command line's
    structured-output tool, the answer bound to the list of marks by a schema. Its first message is proved as the
    reader's is. ``last`` holds the usage and time of the latest call."""
    name = "claude-p"
    session_judge = True

    def flags(self, schema):
        return [*self.base_flags(), "--max-turns", "3", "--system-prompt", JUDGE_SYSTEM, "--json-schema", schema]

    def fingerprint(self):
        shape = {"model": MODEL, "version": self.account.version, "flags": self.flags("<schema>"),
                 "switches": SWITCHES, "login": self.account.identity, "spacing": self.spacing}
        return sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()

    def mark(self, item, seconds=600.0):
        schema = json.dumps({"type": "object", "properties": {"mark": {"type": "string", "enum": list(item["marks"])}},
                             "required": ["mark"], "additionalProperties": False})
        state = {"proof": "the judge gave no first message", "first": None}

        def on_event(event, child):
            if event.get("type") == "system" and event.get("subtype") == "init":
                state["proof"] = proof(event, tools=["StructuredOutput"], servers=[])
                if state["proof"]:
                    child.stop()
            elif event.get("type") == "assistant" and state["first"] is None:
                state["first"] = (event.get("message") or {}).get("usage") or {}

        self.pause()
        started = time.monotonic()
        child, ended, kept, _ = self.run_child(self.flags(schema), judge_text(item), seconds, on_event)
        result = next((e for e in reversed(child.events) if e.get("type") == "result"), None)
        usage = mapped_usage(result, state["first"])
        self.last = {"usage": usage, "seconds": round(time.monotonic() - started, 3)}
        answer = (result or {}).get("structured_output")
        given = answer.get("mark") if isinstance(answer, dict) else None
        cause = state["proof"] or ("the command line kept files for the call" if kept else None) or \
            ("the call was over its time limit" if not ended else None) or abnormal(child, result) or \
            (None if isinstance(given, str) and given.strip() else "the judge gave no structured mark")
        if cause:
            raise RouteError(cause, usage)
        return given
